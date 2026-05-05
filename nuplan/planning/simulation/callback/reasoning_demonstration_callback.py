"""Callback for generating reasoning + planning training data from any instrumented planner."""
import logging
import pathlib
import threading
from collections import defaultdict
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.geometry.compute import lateral_distance, longitudinal_distance
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.database.nuplan_db.nuplan_scenario_queries import get_images_from_lidar_tokens
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback
from nuplan.planning.simulation.history.simulation_history import SimulationHistory, SimulationHistorySample
from nuplan.planning.simulation.observation.observation_type import CameraChannel
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.reasoning_trace import PlanningReasoning  # noqa: backward compat
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.reasoning_demonstration import DemonstrationFile, ReasoningDemonstration
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.utils.multithreading.worker_pool import Task, WorkerPool

logger = logging.getLogger(__name__)

# 8-camera nuPlan channels
NUPLAN_8CAM_CHANNELS = [
    CameraChannel.CAM_F0,
    CameraChannel.CAM_B0,
    CameraChannel.CAM_L0,
    CameraChannel.CAM_L1,
    CameraChannel.CAM_L2,
    CameraChannel.CAM_R0,
    CameraChannel.CAM_R1,
    CameraChannel.CAM_R2,
]

# 3-camera mapping: nuPlan channel -> q7-style name
NUPLAN_3CAM_MAP = {
    CameraChannel.CAM_F0: "front",
    CameraChannel.CAM_R0: "front_right",
    CameraChannel.CAM_L0: "front_left",
}

# History settings matching q7 format
HISTORY_TIME_HORIZON = 2.0  # seconds of history
HISTORY_SAMPLE_INTERVAL = 0.5  # seconds between samples

# Human-readable descriptions for nuPlan scenario types
SCENE_TYPE_DESCRIPTIONS: Dict[str, str] = {
    "unknown": "general driving",
    "high_magnitude_speed": "high-speed driving",
    "medium_magnitude_speed": "moderate-speed driving",
    "low_magnitude_speed": "low-speed driving",
    "high_lateral_acceleration": "sharp lateral maneuver",
    "high_longitudinal_acceleration": "strong acceleration or braking",
    "on_stopline_stop_sign": "stop sign approach",
    "on_stopline_traffic_light": "traffic light intersection",
    "traversing_intersection": "intersection traversal",
    "starting_straight_traffic_light_intersection_traversal": "starting through a traffic light intersection",
    "starting_left_turn_intersection_traversal": "starting a left turn at an intersection",
    "starting_right_turn_intersection_traversal": "starting a right turn at an intersection",
    "starting_u_turn_intersection_traversal": "starting a U-turn at an intersection",
    "behind_long_vehicle": "following a long vehicle",
    "waiting_for_pedestrian_to_cross": "waiting for a pedestrian crossing",
    "stationary_in_traffic": "stationary in traffic",
    "near_multiple_vehicles": "driving near multiple vehicles",
    "changing_lane": "lane change",
    "following_lane_with_lead": "lane following with a lead vehicle",
    "following_lane_without_lead": "lane following without a lead vehicle",
    "near_construction_zone_sign": "near a construction zone",
    "near_pedestrian_at_pickup_dropoff": "near a pedestrian pickup/dropoff area",
    "near_barrier_on_route": "near a barrier on the route",
    "near_high_speed_vehicle": "near a high-speed vehicle",
    "near_trafficcone_on_route": "near traffic cones on the route",
}

# Human-readable descriptions for each planner
PLANNER_DESCRIPTIONS: Dict[str, str] = {
    "ReasoningIDMPlanner": "the IDM (Intelligent Driver Model) planner, which uses car-following dynamics to maintain safe headway and smooth longitudinal control",
    "IDMMobilPlanner": "the IDM-MOBIL planner, which combines Intelligent Driver Model (IDM) with Minimizing Overall Braking Induced by Lane Changes (MOBIL) for multi-lane driving scenarios",
    "ReasoningPDMClosedPlanner": "the PDM (Predictive Driver Model) planner, which generates multiple trajectory proposals across lateral and speed dimensions, simulates them forward, and scores them on safety and performance criteria to select the optimal plan",
}


def _transform_global_to_ego(global_x: float, global_y: float, ego_state: EgoState) -> Tuple[float, float]:
    """Transform global coordinates to ego-relative frame (x=forward, y=left)."""
    reference_pose = ego_state.rear_axle
    point = Point2D(global_x, global_y)
    ego_x = longitudinal_distance(reference_pose, point)
    ego_y = lateral_distance(reference_pose, point)
    return ego_x, ego_y


def _extract_historical_trajectory(
    scenario: AbstractScenario, current_iteration: int, ego_state: EgoState,
) -> str:
    """
    Extract historical ego trajectory and format as text matching q7 style.
    Returns formatted string like: (t-1.0s) [-4.03, 0.5], Acceleration: X 0.05, Y 0.93 m/s^2, ...
    """
    # Determine how much history we can get
    max_history_time = min(HISTORY_TIME_HORIZON, current_iteration * scenario.database_interval)
    if max_history_time < 0.1:
        return "(t-0.0s) [0.0, 0.0]"

    num_samples = int(max_history_time / HISTORY_SAMPLE_INTERVAL)
    if num_samples < 1:
        return "(t-0.0s) [0.0, 0.0]"

    # Get past ego states
    try:
        past_states = list(scenario.get_ego_past_trajectory(
            current_iteration, max_history_time, num_samples
        ))
    except Exception as e:
        logger.warning(f"Failed to get past trajectory at iteration {current_iteration}: {e}")
        return "(t-0.0s) [0.0, 0.0]"

    # Current state as reference
    current_ego = ego_state

    # Build history entries (past_states are ordered from oldest to newest)
    entries = []
    for i, state in enumerate(past_states):
        # Time offset from current
        time_offset = max_history_time - i * HISTORY_SAMPLE_INTERVAL
        if time_offset < 0:
            time_offset = 0.0

        # Transform to ego-relative coordinates
        x, y = _transform_global_to_ego(
            state.rear_axle.x, state.rear_axle.y, current_ego
        )

        # Extract velocity and acceleration in ego frame
        vel_x = state.dynamic_car_state.rear_axle_velocity_2d.x
        vel_y = state.dynamic_car_state.rear_axle_velocity_2d.y
        acc_x = state.dynamic_car_state.rear_axle_acceleration_2d.x
        acc_y = state.dynamic_car_state.rear_axle_acceleration_2d.y

        entries.append(
            f"(t-{time_offset:.1f}s) [{x:.2f}, {y:.2f}], "
            f"Acceleration: X {acc_x:.2f}, Y {acc_y:.2f} m/s^2, "
            f"Velocity: X {vel_x:.2f}, Y {vel_y:.2f} m/s"
        )

    # Add current state (t=0)
    entries.append(
        f"(t-0.0s) [0.0, 0.0], "
        f"Acceleration: X {current_ego.dynamic_car_state.rear_axle_acceleration_2d.x:.2f}, "
        f"Y {current_ego.dynamic_car_state.rear_axle_acceleration_2d.y:.2f} m/s^2, "
        f"Velocity: X {current_ego.dynamic_car_state.rear_axle_velocity_2d.x:.2f}, "
        f"Y {current_ego.dynamic_car_state.rear_axle_velocity_2d.y:.2f} m/s"
    )

    return ", ".join(entries)


def _format_mission_goal(scenario: AbstractScenario, ego_state: EgoState) -> str:
    """Format mission goal in ego-relative coordinates."""
    mission_goal = scenario.get_mission_goal()
    if mission_goal is None:
        return ""
    goal_x, goal_y = _transform_global_to_ego(mission_goal.x, mission_goal.y, ego_state)
    return (
        f" Your destination is approximately {goal_x:.1f}m forward and "
        f"{goal_y:.1f}m {'left' if goal_y >= 0 else 'right'}."
    )


def _build_user_prompt_8cam(
    history_text: str, mission_goal_text: str,
) -> str:
    """Build user prompt for 8-camera nuPlan setup."""
    return (
        "You are an autonomous driving agent. You have access to 8 surround-view camera images: "
        "(1) front view <image>, (2) back view <image>, "
        "(3) left-front view <image>, (4) left-side view <image>, (5) left-rear view <image>, "
        "(6) right-front view <image>, (7) right-side view <image>, (8) right-rear view <image>. "
        "Your task is to predict future waypoints for the vehicle over the next 10 timesteps (5 seconds "
        "at 0.5-second intervals), given the vehicle's intent inferred from the images."
        f"{mission_goal_text} "
        "Provided are the previous ego vehicle status. "
        "Positive x means forward direction while positive y means leftwards. "
        f"The data is presented in the format [x, y]:{history_text}"
    )


def _build_user_prompt_3cam(
    history_text: str, mission_goal_text: str,
) -> str:
    """Build user prompt for 3-camera setup (matching q7 format)."""
    return (
        "You are an autonomous driving agent. You have access to multi-view camera images of a vehicle: "
        "(1) front view (which you should focus on with the most attention) <image>, "
        "(2) front right view <image>, and (3) front left view <image>. "
        "Your task is to do your best to predict future waypoints for the vehicle over the next 10 timesteps "
        "(5 seconds at 0.5-second intervals), "
        "given the vehicle's intent inferred from the images."
        f"{mission_goal_text} "
        "Provided are the previous ego vehicle status. "
        "Positive x means forward direction while positive y means leftwards. "
        f"The data is presented in the format [x, y]:{history_text}"
    )


# Planners produce different native trajectories: IDM outputs 11 pts @0.5s, MOBIL 17 pts @0.5s,
# PDM 81 pts @0.1s. All are resampled to this uniform grid so training data has a consistent format.
_TARGET_NUM_WAYPOINTS = 10
_TARGET_INTERVAL_S = 0.5
_TARGET_HORIZON_S = _TARGET_NUM_WAYPOINTS * _TARGET_INTERVAL_S  # 5.0 seconds


def _trajectory_to_planning_string(trajectory: AbstractTrajectory, ego_state: EgoState) -> str:
    """Convert trajectory to <PLANNING> format with exactly 10 ego-relative waypoints at 0.5s.

    Works for any planner regardless of internal sampling rate:
    - IDM (11 states @ 0.5s): already correct, uses get_sampled_trajectory path
    - MOBIL (~17 states @ 0.5s): truncated to 10 via interpolation
    - PDM (~81 states @ 0.1s): resampled to 10 via interpolation
    """
    start_us = trajectory.start_time.time_us
    # Generate 10 target time points: t=0.5s, 1.0s, ..., 5.0s from start
    target_times = [
        TimePoint(int(start_us + (i + 1) * _TARGET_INTERVAL_S * 1e6))
        for i in range(_TARGET_NUM_WAYPOINTS)
    ]

    # Clamp to trajectory end time if needed
    end_us = trajectory.end_time.time_us
    target_times = [t for t in target_times if t.time_us <= end_us]

    if len(target_times) < _TARGET_NUM_WAYPOINTS:
        logger.warning(
            f"Trajectory too short for {_TARGET_NUM_WAYPOINTS} waypoints at {_TARGET_INTERVAL_S}s. "
            f"Duration: {(end_us - start_us) / 1e6:.1f}s. Using {len(target_times)} points."
        )

    states = trajectory.get_state_at_times(target_times)
    coords = []
    for state in states:
        if hasattr(state, 'rear_axle'):
            x, y = state.rear_axle.x, state.rear_axle.y
        elif hasattr(state, 'center'):
            x, y = state.center.x, state.center.y
        else:
            raise ValueError(f"Cannot extract coordinates from {type(state)}")

        ego_x, ego_y = _transform_global_to_ego(x, y, ego_state)
        coords.append([round(ego_x, 2), round(ego_y, 2)])

    coord_strings = [f"[{x:.2f}, {y:.2f}]" for x, y in coords]
    coords_formatted = ", ".join(coord_strings)

    return (
        f"<PLANNING>Predicted future movement details for the next {_TARGET_HORIZON_S:.0f} seconds "
        f"(sampled at {_TARGET_INTERVAL_S}-second intervals), including BEV location in x and y directions "
        f"(in meters). Positive x means forward direction while positive y means leftwards. "
        f"The output is formatted as [x, y]: {coords_formatted}</PLANNING>"
    )


def _build_scene_classification_header(scenario_type: str, planner_name: str) -> str:
    """Build [Scene Classification] header for reasoning block."""
    scene_desc = SCENE_TYPE_DESCRIPTIONS.get(scenario_type, scenario_type.replace("_", " "))
    planner_desc = PLANNER_DESCRIPTIONS.get(planner_name, planner_name)
    return (
        f"[Scene Classification] This is a {scene_desc} scenario. "
        f"Using {planner_desc} for trajectory planning guidance.\n"
    )


def _build_assistant_content(
    reasoning: Optional[PlanningReasoning],
    trajectory: AbstractTrajectory,
    ego_state: EgoState,
    goal_distance_x: float = 0.0,
    goal_distance_y: float = 0.0,
    reasoning_mode: str = "concise",
    reasoning_string: Optional[str] = None,
    scenario_type: str = "unknown",
    planner_name: str = "",
) -> str:
    """Build assistant response with reasoning + planning.

    Supports two reasoning sources (checked in order):
    1. PlanningReasoning object (structured, from ReasoningIDMPlanner)
    2. Raw reasoning string (from get_last_step_reasoning(), e.g. MOBIL or PDM planners)

    :param reasoning: Structured PlanningReasoning object (IDM planner)
    :param reasoning_string: Raw reasoning text (MOBIL/PDM planners)
    :param reasoning_mode: "concise" for short structured text, "detailed" for chain-of-thought.
    :param scenario_type: nuPlan scenario type for scene classification header.
    :param planner_name: Planner class name for scene classification header.
    """
    scene_header = _build_scene_classification_header(scenario_type, planner_name)
    parts = []

    # Source 1: Structured PlanningReasoning object (IDM)
    # Inject scene header inside the <REASONING> tag
    if reasoning is not None:
        if reasoning_mode == "detailed":
            raw_text = reasoning.to_detailed_text(goal_distance_x, goal_distance_y)
        else:
            raw_text = reasoning.to_concise_text(goal_distance_x, goal_distance_y)
        # Insert scene header after <REASONING>\n
        raw_text = raw_text.replace("<REASONING>\n", f"<REASONING>\n{scene_header}\n", 1)
        parts.append(raw_text)
    # Source 2: Raw reasoning string (from get_last_step_reasoning())
    elif reasoning_string:
        parts.append(f"<REASONING>\n{scene_header}\n{reasoning_string.strip()}\n</REASONING>")
    else:
        # No reasoning available — still add scene classification as minimal reasoning
        parts.append(f"<REASONING>\n{scene_header}</REASONING>")

    parts.append(_trajectory_to_planning_string(trajectory, ego_state))
    return "\n".join(parts)


@dataclass
class ReasoningDemoInput:
    """Container for one timeframe's demonstration data."""
    image_paths_8cam: List[str]
    image_paths_3cam: List[str]
    trajectory: AbstractTrajectory
    ego_state: EgoState
    reasoning: Optional[PlanningReasoning]
    history_text: str
    mission_goal_text: str
    goal_distance_x: float
    goal_distance_y: float
    reasoning_string: Optional[str] = None  # Raw text from get_last_step_reasoning()
    scenario_type: str = "unknown"
    planner_name: str = ""


def _save_reasoning_demonstrations(
    file_name_8cam: pathlib.Path,
    file_name_3cam: pathlib.Path,
    scenario_name: str,
    demo_inputs: List[ReasoningDemoInput],
    reasoning_mode: str = "concise",
) -> None:
    """Save demonstrations in both 8-camera and 3-camera formats."""
    demos_8cam = []
    demos_3cam = []

    for idx, inp in enumerate(demo_inputs):
        assistant_content = _build_assistant_content(
            inp.reasoning, inp.trajectory, inp.ego_state,
            inp.goal_distance_x, inp.goal_distance_y,
            reasoning_mode=reasoning_mode,
            reasoning_string=inp.reasoning_string,
            scenario_type=inp.scenario_type,
            planner_name=inp.planner_name,
        )
        user_prompt_8cam = _build_user_prompt_8cam(inp.history_text, inp.mission_goal_text)
        user_prompt_3cam = _build_user_prompt_3cam(inp.history_text, inp.mission_goal_text)

        demos_8cam.append(ReasoningDemonstration(
            id=f"{scenario_name}_{idx}",
            images=inp.image_paths_8cam,
            messages=[
                {'role': 'user', 'content': user_prompt_8cam},
                {'role': 'assistant', 'content': assistant_content},
            ],
        ))

        if inp.image_paths_3cam:
            demos_3cam.append(ReasoningDemonstration(
                id=f"{scenario_name}_{idx}",
                images=inp.image_paths_3cam,
                messages=[
                    {'role': 'user', 'content': user_prompt_3cam},
                    {'role': 'assistant', 'content': assistant_content},
                ],
            ))

    # Save 8-camera file
    if demos_8cam:
        DemonstrationFile(file_path=file_name_8cam, demonstrations=demos_8cam).save_to_file()

    # Save 3-camera file
    if demos_3cam:
        DemonstrationFile(file_path=file_name_3cam, demonstrations=demos_3cam).save_to_file()


class ReasoningDemonstrationCallback(AbstractCallback):
    """
    Callback that collects IDMPlanner reasoning traces, historical trajectories,
    camera images, and mission goals to produce reasoning+planning training data.
    Outputs both 8-camera and 3-camera format JSON files.
    """

    def __init__(
        self,
        output_directory: Union[str, pathlib.Path],
        demonstration_dir: Union[str, pathlib.Path] = 'reasoning_demonstrations',
        worker_pool: Optional[WorkerPool] = None,
        reasoning_mode: str = 'concise',
    ):
        """
        :param reasoning_mode: "concise" for short structured reasoning,
                               "detailed" for chain-of-thought reasoning.
        """
        self._output_directory = pathlib.Path(output_directory) / demonstration_dir
        self._pool = worker_pool
        self._reasoning_mode = reasoning_mode
        self._futures: List[Future[None]] = []
        # Per-scenario storage for thread safety in parallel mode.
        # Key: scenario_name, Value: list of ReasoningDemoInput
        self._scenario_demos: Dict[str, List[ReasoningDemoInput]] = defaultdict(list)
        self._lock = threading.Lock()

    def __getstate__(self) -> dict:
        """Allow pickling for ProcessPoolExecutor (Lock cannot be pickled)."""
        state = self.__dict__.copy()
        del state['_lock']
        return state

    def __setstate__(self, state: dict) -> None:
        """Recreate lock after unpickling in subprocess."""
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @property
    def futures(self) -> List[Future[None]]:
        return self._futures

    def _scenario_key(self, setup: SimulationSetup) -> str:
        """Unique key for a scenario (log_name + scenario_name to avoid collisions)."""
        return f"{setup.scenario.log_name}/{setup.scenario.scenario_name}"

    def on_initialization_start(self, setup: SimulationSetup, planner: AbstractPlanner) -> None:
        scenario_directory = self._get_scenario_folder(planner.name(), setup.scenario)
        if not is_s3_path(scenario_directory):
            scenario_directory.mkdir(exist_ok=True, parents=True)

    def on_initialization_end(self, setup: SimulationSetup, planner: AbstractPlanner) -> None:
        pass

    def on_step_start(self, setup: SimulationSetup, planner: AbstractPlanner) -> None:
        pass

    def on_step_end(self, setup: SimulationSetup, planner: AbstractPlanner, sample: SimulationHistorySample) -> None:
        pass

    def on_planner_start(self, setup: SimulationSetup, planner: AbstractPlanner) -> None:
        pass

    def on_planner_end(
        self, setup: SimulationSetup, planner: AbstractPlanner, trajectory: AbstractTrajectory
    ) -> None:
        """Collect reasoning + images + history after each planning call."""
        scenario = setup.scenario
        key = self._scenario_key(setup)

        with self._lock:
            current_iteration = len(self._scenario_demos[key])

        # Get lidar tokens for camera image retrieval
        lidar_tokens = scenario.get_scenario_tokens()
        if current_iteration >= len(lidar_tokens):
            logger.warning(f"Iteration {current_iteration} exceeds lidar tokens length {len(lidar_tokens)}")
            return

        # Collect camera images
        current_token = [lidar_tokens[current_iteration]]
        all_camera_channels = [ch.value for ch in CameraChannel]
        images = list(get_images_from_lidar_tokens(
            scenario._log_file, current_token, all_camera_channels
        ))

        # Build image path mappings by channel
        image_by_channel = {}
        for image in images:
            if image.filename_jpg is not None:
                sensor_root = scenario._sensor_root or scenario._data_root
                abs_path = str(pathlib.Path(sensor_root) / image.filename_jpg)
                # Extract channel name from the image object
                if hasattr(image, 'channel'):
                    image_by_channel[image.channel] = abs_path

        # 8-camera paths (ordered)
        image_paths_8cam = []
        for ch in NUPLAN_8CAM_CHANNELS:
            path = image_by_channel.get(ch.value, "")
            if path:
                image_paths_8cam.append(path)

        # 3-camera paths (front, front_right, front_left)
        image_paths_3cam = []
        for ch in NUPLAN_3CAM_MAP:
            path = image_by_channel.get(ch.value, "")
            if path:
                image_paths_3cam.append(path)

        # Get ego state for coordinate transforms
        ego_state = scenario.get_ego_state_at_iteration(current_iteration)

        # Extract historical trajectory text
        history_text = _extract_historical_trajectory(scenario, current_iteration, ego_state)

        # Mission goal
        mission_goal_text = _format_mission_goal(scenario, ego_state)
        mission_goal = scenario.get_mission_goal()
        goal_dx, goal_dy = 0.0, 0.0
        if mission_goal is not None:
            goal_dx, goal_dy = _transform_global_to_ego(mission_goal.x, mission_goal.y, ego_state)

        # Get reasoning trace from any instrumented planner (duck typing)
        # Source 1: PlanningReasoning object (ReasoningIDMPlanner)
        reasoning = getattr(planner, '_last_reasoning', None)
        # Source 2: Raw string from get_last_step_reasoning() (MOBIL, PDM planners)
        reasoning_string = None
        if reasoning is None and hasattr(planner, 'get_last_step_reasoning'):
            reasoning_string = planner.get_last_step_reasoning() or None
            if reasoning_string is not None and not reasoning_string.strip():
                reasoning_string = None

        demo_input = ReasoningDemoInput(
            image_paths_8cam=image_paths_8cam,
            image_paths_3cam=image_paths_3cam,
            trajectory=trajectory,
            ego_state=ego_state,
            reasoning=reasoning,
            history_text=history_text,
            mission_goal_text=mission_goal_text,
            goal_distance_x=goal_dx,
            goal_distance_y=goal_dy,
            reasoning_string=reasoning_string,
            scenario_type=scenario.scenario_type,
            planner_name=planner.name(),
        )

        with self._lock:
            self._scenario_demos[key].append(demo_input)

    def on_simulation_start(self, setup: SimulationSetup) -> None:
        pass

    def on_simulation_end(
        self, setup: SimulationSetup, planner: AbstractPlanner, history: SimulationHistory
    ) -> None:
        """Save all collected demonstrations at simulation end."""
        key = self._scenario_key(setup)

        with self._lock:
            demo_inputs = self._scenario_demos.pop(key, [])

        if not demo_inputs:
            logger.warning(f"No demo inputs for scenario {setup.scenario.scenario_name}")
            return

        logger.info(
            f"Saving {len(demo_inputs)} reasoning demos for {setup.scenario.scenario_name}"
        )

        scenario_dir = self._get_scenario_folder(planner.name(), setup.scenario)
        scenario_name = setup.scenario.scenario_name
        file_8cam = scenario_dir / f"{scenario_name}_8cam.json"
        file_3cam = scenario_dir / f"{scenario_name}_3cam.json"

        if self._pool is not None:
            with self._lock:
                self._futures.append(
                    self._pool.submit(
                        Task(_save_reasoning_demonstrations, num_cpus=1, num_gpus=0),
                        file_8cam, file_3cam, scenario_name,
                        demo_inputs,
                        self._reasoning_mode,
                    )
                )
        else:
            _save_reasoning_demonstrations(
                file_8cam, file_3cam, scenario_name,
                demo_inputs,
                self._reasoning_mode,
            )

    def _get_scenario_folder(self, planner_name: str, scenario: AbstractScenario) -> pathlib.Path:
        return (
            self._output_directory / planner_name / scenario.scenario_type
            / scenario.log_name / scenario.scenario_name
        )
