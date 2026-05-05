"""
IDMPlanner with causally-aligned reasoning trace collection.

Design: Instead of reimplementing the trajectory computation loop, this class
overrides the helper methods that AbstractIDMPlanner._get_planned_trajectory()
calls during its loop. This guarantees bit-for-bit identical trajectories to
IDMPlanner while capturing reasoning metadata as pure instrumentation.

Overridden methods (instrumentation only — all delegate to parent):
  - _get_red_light_leading_idm_state: captures red light detection metadata
  - _get_leading_idm_agent: captures vehicle detection metadata
  - _get_free_road_leading_idm_state: captures free road status
  - _propagate: records IDM computation values and post-propagation state
"""
import logging
from math import cos, sin, sqrt
from typing import List, Optional, Tuple

import numpy as np
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.scene_object import SceneObject
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState, IDMLeadAgentState
from nuplan.planning.simulation.planner.abstract_idm_planner import AbstractIDMPlanner
from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
from nuplan.planning.simulation.reasoning_trace import (
    MAX_NEARBY_OBJECTS, NearbyObject, PlanningReasoning, StepReasoning,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory

logger = logging.getLogger(__name__)


class ReasoningIDMPlanner(IDMPlanner):
    """
    IDMPlanner with causally-aligned reasoning trace collection.

    The trajectory is computed by the EXACT same code path as IDMPlanner
    (via AbstractIDMPlanner._get_planned_trajectory). Reasoning traces are
    captured by overriding helper methods called within that loop, ensuring
    the reasoning always describes the actual planning decisions.
    """

    requires_scenario: bool = False

    def __init__(
        self,
        target_velocity: float,
        min_gap_to_lead_agent: float,
        headway_time: float,
        accel_max: float,
        decel_max: float,
        planned_trajectory_samples: int,
        planned_trajectory_sample_interval: float,
        occupancy_map_radius: float,
    ):
        super().__init__(
            target_velocity,
            min_gap_to_lead_agent,
            headway_time,
            accel_max,
            decel_max,
            planned_trajectory_samples,
            planned_trajectory_sample_interval,
            occupancy_map_radius,
        )
        # Reasoning output
        self._last_reasoning: Optional[PlanningReasoning] = None
        self._route_found: bool = False
        self._num_route_segments: int = 0

        # Per-planning-call instrumentation state (active only when _collecting is True)
        self._collecting: bool = False
        self._step_reasonings: List[StepReasoning] = []
        self._step_counter: int = 0
        self._current_lead_info: Tuple[str, float, float] = ("free_road", 0.0, 0.0)

    # \u2500\u2500 Route initialization (captures metadata, delegates to parent) \u2500\u2500

    def _initialize_ego_path(self, ego_state: EgoState) -> None:
        """Capture route search metadata before delegating to parent."""
        if len(self._route_roadblocks) < 2:
            raise RuntimeError(
                f"Route has only {len(self._route_roadblocks)} roadblock(s), "
                f"need at least 2 for IDM planning. Skipping this scenario."
            )
        # BFS is called again by super, but it's cheap
        route_plan, path_found = self._breadth_first_search(ego_state)
        self._route_found = path_found
        self._num_route_segments = len(route_plan)
        super()._initialize_ego_path(ego_state)

    # \u2500\u2500 Instrumented helper methods \u2500\u2500
    # These override the methods called by AbstractIDMPlanner._get_leading_object()
    # and AbstractIDMPlanner._get_planned_trajectory() to capture metadata without
    # changing any computation.

    def _get_red_light_leading_idm_state(self, relative_distance: float) -> IDMLeadAgentState:
        """Override (static\u2192instance) to capture red light detection."""
        result = AbstractIDMPlanner._get_red_light_leading_idm_state(relative_distance)
        if self._collecting:
            self._current_lead_info = ("red_light", relative_distance, 0.0)
        return result

    def _get_leading_idm_agent(
        self, ego_state: EgoState, agent: SceneObject, relative_distance: float
    ) -> IDMLeadAgentState:
        """Override (static\u2192instance) to capture vehicle detection."""
        result = AbstractIDMPlanner._get_leading_idm_agent(ego_state, agent, relative_distance)
        if self._collecting:
            self._current_lead_info = ("vehicle", relative_distance, result.velocity)
        return result

    def _get_free_road_leading_idm_state(
        self, ego_state: EgoState, ego_idm_state: IDMAgentState
    ) -> IDMLeadAgentState:
        """Override to capture free road status."""
        result = super()._get_free_road_leading_idm_state(ego_state, ego_idm_state)
        if self._collecting:
            self._current_lead_info = ("free_road", result.progress, 0.0)
        return result

    def _propagate(self, ego: IDMAgentState, lead_agent: IDMLeadAgentState, tspan: float) -> None:
        """Override to record IDM values before parent propagates ego state."""
        if self._collecting:
            s_star, s_alpha, clamped_acc, min_gap_val, headway_val, interaction_val = (
                self._record_idm_values(ego.velocity, lead_agent)
            )

        # Parent does the actual state update (calls self._policy.solve_forward_euler_idm_policy)
        super()._propagate(ego, lead_agent, tspan)

        if self._collecting:
            step = StepReasoning(
                step_index=self._step_counter,
                time_offset=(self._step_counter + 1) * self._planned_trajectory_sample_interval,
                leading_object_type=self._current_lead_info[0],
                relative_distance=self._current_lead_info[1],
                lead_velocity=self._current_lead_info[2],
                desired_gap=s_star,
                actual_gap=s_alpha,
                computed_acceleration=clamped_acc,
                ego_velocity=ego.velocity,  # post-propagation value set by super()._propagate
                min_gap=min_gap_val,
                headway_term=headway_val,
                interaction_term=interaction_val,
            )
            self._step_reasonings.append(step)
            self._step_counter += 1

    def _record_idm_values(
        self, ego_velocity: float, lead_agent: IDMLeadAgentState
    ) -> Tuple[float, float, float, float, float, float]:
        """
        Compute IDM intermediate values for the reasoning trace (recording only).

        This mirrors the math in IDMPolicy.idm_model / solve_forward_euler_idm_policy
        to extract s_star, s_alpha, clamped acceleration, and formula components.
        It does NOT affect the trajectory \u2014 the actual propagation is done by super()._propagate().

        Returns: (s_star, s_alpha, clamped_acc, min_gap, headway_term, interaction_term)
        """
        params = self._policy.idm_params
        target_velocity, min_gap, headway_time, accel_max, decel_max = params

        v_agent = ego_velocity
        v_lead = lead_agent.velocity
        x_lead = lead_agent.progress
        l_r_lead = lead_agent.length_rear

        # IDM formula components
        headway_term = v_agent * headway_time
        interaction_term = (v_agent * (v_agent - v_lead)) / (
            2 * sqrt(max(accel_max * decel_max, 1e-6))
        )

        # Desired gap (s*) = min_gap + headway_term + interaction_term
        s_star = min_gap + headway_term + interaction_term

        # Actual gap (s_alpha) \u2014 _propagate passes IDMAgentState(0, v) so x_agent=0
        s_alpha = max(x_lead - l_r_lead, min_gap)

        # Acceleration \u2014 same formula as IDMPolicy.idm_model
        acceleration_exponent = 4
        if target_velocity > 0:
            v_dot = accel_max * (
                1 - (v_agent / target_velocity) ** acceleration_exponent - (s_star / s_alpha) ** 2
            )
        else:
            v_dot = 0.0

        # Clamp \u2014 same as solve_forward_euler_idm_policy
        clamped_acc = min(max(-decel_max, v_dot), accel_max)

        return s_star, s_alpha, clamped_acc, min_gap, headway_term, interaction_term

    # \u2500\u2500 Nearby objects extraction \u2500\u2500

    @staticmethod
    def _extract_nearby_objects(
        ego_state: EgoState,
        unique_observations: dict,
        max_objects: int = MAX_NEARBY_OBJECTS,
    ) -> List[NearbyObject]:
        """
        Extract nearby objects with ego-relative positions from the occupancy map.
        Returns objects sorted by distance, limited to max_objects.
        """
        ego_x, ego_y = ego_state.center.x, ego_state.center.y
        ego_heading = ego_state.center.heading
        cos_h, sin_h = cos(ego_heading), sin(ego_heading)

        nearby: List[NearbyObject] = []
        for _token, det in unique_observations.items():
            dx = det.center.x - ego_x
            dy = det.center.y - ego_y
            # Transform to ego frame (forward=+x, left=+y)
            rel_x = dx * cos_h + dy * sin_h
            rel_y = -dx * sin_h + dy * cos_h
            distance = sqrt(dx * dx + dy * dy)

            # Get speed (Agent has velocity, StaticObject doesn't)
            speed = 0.0
            if hasattr(det, 'velocity'):
                try:
                    speed = float(np.hypot(det.velocity.x, det.velocity.y))
                except (AttributeError, TypeError):
                    pass

            obj_type = det.tracked_object_type.name.lower()
            nearby.append(NearbyObject(
                object_type=obj_type,
                relative_x=rel_x,
                relative_y=rel_y,
                distance=distance,
                speed=speed,
                length=getattr(det.box, 'length', 0.0),
                width=getattr(det.box, 'width', 0.0),
            ))

        nearby.sort(key=lambda o: o.distance)
        return nearby[:max_objects]

    # \u2500\u2500 Main entry point \u2500\u2500

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        """
        Wrap the parent's planning with reasoning collection.

        Setup (occupancy map, traffic lights) is reproduced here so we can count
        scene objects for the reasoning trace. The CORE trajectory computation
        uses self._get_planned_trajectory() which is the parent's
        AbstractIDMPlanner._get_planned_trajectory \u2014 our overridden helper
        methods (_get_leading_object helpers + _propagate) capture metadata
        from within that loop.
        """
        ego_state, observations = current_input.history.current_state

        if not self._initialized:
            self._initialize_ego_path(ego_state)
            self._initialized = True

        # Create occupancy map (same as parent)
        occupancy_map, unique_observations = self._construct_occupancy_map(ego_state, observations)
        traffic_light_data = current_input.traffic_light_data
        self._annotate_occupancy_map(traffic_light_data, occupancy_map)

        # Count scene context for reasoning
        num_detected_objects = len(unique_observations)
        num_red_lights = sum(
            1 for data in traffic_light_data
            if data.status == TrafficLightStatusType.RED
            and str(data.lane_connector_id) in (self._candidate_lane_edge_ids or [])
        )
        initial_velocity = ego_state.dynamic_car_state.center_velocity_2d.x

        # Extract nearby objects for richer scene description
        nearby_objects = self._extract_nearby_objects(ego_state, unique_observations)

        # Start instrumentation
        self._collecting = True
        self._step_reasonings = []
        self._step_counter = 0

        # Use parent's EXACT planning code path \u2014 our overridden helper methods
        # capture reasoning metadata from within the loop
        trajectory = self._get_planned_trajectory(ego_state, occupancy_map, unique_observations)

        # Stop instrumentation and build reasoning
        self._collecting = False
        self._last_reasoning = PlanningReasoning(
            target_velocity=self._policy.target_velocity,
            route_found=self._route_found,
            num_route_segments=self._num_route_segments,
            num_detected_objects=num_detected_objects,
            num_red_lights=num_red_lights,
            initial_ego_velocity=initial_velocity,
            steps=self._step_reasonings,
            nearby_objects=nearby_objects,
        )

        return trajectory
