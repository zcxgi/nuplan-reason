"""
ReasoningPDMClosedPlanner: PDMClosedPlanner with detailed reasoning extraction.

Subclasses PDMClosedPlanner to instrument the proposal→simulate→score→select pipeline,
extracting structured reasoning that explains WHY a particular trajectory was chosen.
The reasoning is stored via _step_reasoning (compatible with get_last_step_reasoning()).
"""
import gc
import logging
import sys
import warnings
from math import cos, sin, sqrt
from pathlib import Path
from typing import List, Optional, Type

import numpy as np
from nuplan.planning.simulation.observation.observation_type import (
    DetectionsTracks,
    Observation,
)
from nuplan.planning.simulation.planner.abstract_planner import (
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
    InterpolatedTrajectory,
)
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

# Ensure tuplan_garage is importable (package root is third_party/tuplan_garage, not third_party)
_tuplan_garage_root = Path(__file__).parents[4] / "third_party" / "tuplan_garage"
if str(_tuplan_garage_root) not in sys.path:
    sys.path.insert(0, str(_tuplan_garage_root))

from tuplan_garage.planning.simulation.planner.pdm_planner.abstract_pdm_closed_planner import (
    AbstractPDMClosedPlanner,
)
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation_utils import (
    get_drivable_area_map,
)
from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.batch_idm_policy import (
    BatchIDMPolicy,
)
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    MultiMetricIndex,
    StateIndex,
    WeightedMetricIndex,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)
logger = logging.getLogger(__name__)

# Maximum nearby objects to list in reasoning
_MAX_NEARBY_OBJECTS = 8


class ReasoningPDMClosedPlanner(AbstractPDMClosedPlanner):
    """PDM-Closed planner with detailed reasoning extraction."""

    requires_scenario: bool = False

    def __init__(
        self,
        trajectory_sampling: TrajectorySampling,
        proposal_sampling: TrajectorySampling,
        idm_policies: BatchIDMPolicy,
        lateral_offsets: Optional[List[float]],
        map_radius: float,
    ):
        super().__init__(
            trajectory_sampling,
            proposal_sampling,
            idm_policies,
            lateral_offsets,
            map_radius,
        )
        self._lateral_offsets_config = lateral_offsets or []

    def initialize(self, initialization: PlannerInitialization) -> None:
        """Inherited, see superclass."""
        self._iteration = 0
        self._map_api = initialization.map_api
        self._load_route_dicts(initialization.route_roadblock_ids)
        gc.collect()

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def observation_type(self) -> Type[Observation]:
        """Inherited, see superclass."""
        return DetectionsTracks

    def compute_planner_trajectory(
        self, current_input: PlannerInput
    ) -> AbstractTrajectory:
        """Compute trajectory and extract reasoning from PDM decision process."""
        gc.disable()
        ego_state, _ = current_input.history.current_state

        if self._iteration == 0:
            self._route_roadblock_correction(ego_state)

        self._drivable_area_map = get_drivable_area_map(
            self._map_api, ego_state, self._map_radius
        )

        # Clear reasoning for this step
        self._step_reasoning = []

        trajectory = self._get_closed_loop_trajectory_with_reasoning(current_input)

        self._iteration += 1
        return trajectory

    def _get_closed_loop_trajectory_with_reasoning(
        self,
        current_input: PlannerInput,
    ) -> InterpolatedTrajectory:
        """
        PDM closed-loop trajectory generation with reasoning extraction.
        Mirrors AbstractPDMClosedPlanner._get_closed_loop_trajectory() but captures
        intermediate results for reasoning.
        """
        ego_state, observation = current_input.history.current_state

        # 1. Environment forecast and observation update
        self._observation.update(
            ego_state,
            observation,
            current_input.traffic_light_data,
            self._route_lane_dict,
        )

        # 2. Centerline extraction and proposal update
        self._update_proposal_manager(ego_state)

        # 3. Generate/Unroll proposals
        proposals_array = self._generator.generate_proposals(
            ego_state, self._observation, self._proposal_manager
        )

        # 4. Simulate proposals
        simulated_proposals_array = self._simulator.simulate_proposals(
            proposals_array, ego_state
        )

        # 5. Score proposals
        proposal_scores = self._scorer.score_proposals(
            simulated_proposals_array,
            ego_state,
            self._observation,
            self._centerline,
            self._route_lane_dict,
            self._drivable_area_map,
            self._map_api,
        )

        # === Extract reasoning from PDM internals ===
        self._extract_reasoning(ego_state, proposal_scores)

        # 6.a Apply brake if emergency
        trajectory = self._emergency_brake.brake_if_emergency(
            ego_state, proposal_scores, self._scorer
        )

        if trajectory is not None:
            self._extract_emergency_brake_reasoning(ego_state, proposal_scores)
        else:
            # 6.b Select best proposal
            best_idx = int(np.argmax(proposal_scores))
            trajectory = self._generator.generate_trajectory(best_idx)

            # Add selection reasoning + rejected alternatives
            self._add_selection_reasoning(best_idx, proposal_scores)

        return trajectory

    def _extract_reasoning(
        self,
        ego_state,
        proposal_scores: np.ndarray,
    ) -> None:
        """Extract structured reasoning from PDM's scoring internals."""

        # --- Scene context ---
        ego_speed = float(np.hypot(
            ego_state.dynamic_car_state.rear_axle_velocity_2d.x,
            ego_state.dynamic_car_state.rear_axle_velocity_2d.y,
        ))

        # Count nearby objects from observation.
        # Prefer the public property; _unique_objects is None before observation.update() is called,
        # which would happen if this method were called before _get_closed_loop_trajectory_with_reasoning.
        n_objects = 0
        if hasattr(self._observation, 'unique_objects') and self._observation.unique_objects is not None:
            n_objects = len(self._observation.unique_objects)
        elif hasattr(self._observation, '_unique_objects') and self._observation._unique_objects is not None:
            n_objects = len(self._observation._unique_objects)

        # Get speed limit from proposal manager
        speed_limit = None
        if self._proposal_manager is not None:
            speed_limit = getattr(self._proposal_manager, '_current_speed_limit', None)
            if speed_limit is None:
                speed_limit = getattr(self._proposal_manager, 'max_target_velocity', None)

        scene_parts = [f"Ego speed: {ego_speed:.1f} m/s."]
        if speed_limit is not None:
            scene_parts.append(f"Speed limit: {speed_limit:.1f} m/s.")
        scene_parts.append(f"{n_objects} tracked objects nearby.")
        self._step_reasoning.append(f"[Scene] {' '.join(scene_parts)}")

        # --- Nearby objects detail ---
        self._add_nearby_objects_reasoning(ego_state)

        # --- Proposal info ---
        n_lateral = self._proposal_manager.num_lateral_proposals if self._proposal_manager else 1
        n_longitudinal = self._idm_policies.num_policies
        n_total = n_lateral * n_longitudinal

        lateral_desc = self._get_lateral_description()
        speed_fracs = self._get_speed_fraction_description()

        self._step_reasoning.append(
            f"[Proposals] Generated {n_total} trajectory proposals "
            f"({n_lateral} lateral x {n_longitudinal} speed profiles). "
            f"Lateral paths: {lateral_desc}. Speed profiles: {speed_fracs}."
        )

        # --- Safety evaluation (multiplicative metrics) ---
        multi_metrics = self._scorer._multi_metrics  # shape: [3, n_proposals]
        if multi_metrics is not None:
            collision_pass = int(np.sum(multi_metrics[MultiMetricIndex.NO_COLLISION] > 0.5))
            drivable_pass = int(np.sum(multi_metrics[MultiMetricIndex.DRIVABLE_AREA] > 0.5))
            direction_pass = int(np.sum(multi_metrics[MultiMetricIndex.DRIVING_DIRECTION] > 0.5))

            self._step_reasoning.append(
                f"[Safety Evaluation] "
                f"Collision-free: {collision_pass}/{n_total}. "
                f"Within drivable area: {drivable_pass}/{n_total}. "
                f"Correct driving direction: {direction_pass}/{n_total}."
            )

        # --- Performance evaluation (weighted metrics) ---
        weighted_metrics = self._scorer._weighted_metrics  # shape: [3, n_proposals]
        progress_raw = self._scorer._progress_raw  # shape: [n_proposals]
        if weighted_metrics is not None and progress_raw is not None:
            best_progress_idx = int(np.argmax(progress_raw))
            best_progress = float(progress_raw[best_progress_idx])
            ttc_safe = int(np.sum(weighted_metrics[WeightedMetricIndex.TTC] > 0.5))
            comfort_pass = int(np.sum(weighted_metrics[WeightedMetricIndex.COMFORTABLE] > 0.5))

            self._step_reasoning.append(
                f"[Performance Evaluation] "
                f"Best progress: {best_progress:.1f}m (proposal #{best_progress_idx}). "
                f"TTC safe: {ttc_safe}/{n_total}. "
                f"Comfortable: {comfort_pass}/{n_total}."
            )

    def _add_nearby_objects_reasoning(self, ego_state) -> None:
        """List top-K nearby objects with type, position, and velocity."""
        # Same public-first access pattern as _extract_reasoning for the same reason.
        objects_dict = None
        if hasattr(self._observation, 'unique_objects') and self._observation.unique_objects is not None:
            objects_dict = self._observation.unique_objects
        elif hasattr(self._observation, '_unique_objects') and self._observation._unique_objects is not None:
            objects_dict = self._observation._unique_objects

        if not objects_dict:
            return

        ego_x, ego_y = ego_state.center.x, ego_state.center.y
        ego_heading = ego_state.center.heading
        cos_h, sin_h = cos(ego_heading), sin(ego_heading)

        obj_entries = []
        for _token, obj in objects_dict.items():
            dx = obj.center.x - ego_x
            dy = obj.center.y - ego_y
            rel_x = dx * cos_h + dy * sin_h   # forward
            rel_y = -dx * sin_h + dy * cos_h  # left
            distance = sqrt(dx * dx + dy * dy)

            speed = 0.0
            if hasattr(obj, 'velocity'):
                try:
                    speed = float(np.hypot(obj.velocity.x, obj.velocity.y))
                except (AttributeError, TypeError):
                    pass

            obj_type = obj.tracked_object_type.name.lower()
            obj_len = getattr(obj.box, 'length', 0.0)
            obj_wid = getattr(obj.box, 'width', 0.0)
            obj_entries.append((obj_type, rel_x, rel_y, distance, speed, obj_len, obj_wid))

        obj_entries.sort(key=lambda e: e[3])  # sort by distance
        obj_entries = obj_entries[:_MAX_NEARBY_OBJECTS]

        if not obj_entries:
            return

        parts = []
        for obj_type, rel_x, rel_y, dist, speed, obj_len, obj_wid in obj_entries:
            # Direction
            if abs(rel_y) < 1.0:
                lat = ""
            elif rel_y > 0:
                lat = "-left"
            else:
                lat = "-right"
            lon = "ahead" if rel_x > 1.0 else ("behind" if rel_x < -1.0 else "beside")
            direction = f"{lon}{lat}"

            speed_str = "stationary" if speed < 0.1 else f"{speed:.1f} m/s"
            size_str = ""
            if obj_len > 0.1 and obj_wid > 0.1 and obj_type in ("vehicle", "bicycle"):
                size_str = f", {obj_len:.1f}\u00d7{obj_wid:.1f}m"

            type_name = obj_type.replace("_", " ").capitalize()
            parts.append(f"{type_name} {dist:.1f}m {direction} ({speed_str}{size_str})")

        self._step_reasoning.append(f"[Nearby Objects] {', '.join(parts)}.")

    def _add_selection_reasoning(
        self,
        best_idx: int,
        proposal_scores: np.ndarray,
    ) -> None:
        """Add reasoning about why the best proposal was selected and why others were rejected."""
        n_lateral = self._proposal_manager.num_lateral_proposals if self._proposal_manager else 1
        n_longitudinal = self._idm_policies.num_policies

        # Decode proposal index into lateral/longitudinal components
        lateral_idx = best_idx // n_longitudinal
        longitudinal_idx = best_idx % n_longitudinal

        lateral_label = self._get_lateral_label(lateral_idx)

        # Speed fraction info
        speed_fracs = self._idm_policies._speed_limit_fractions
        if longitudinal_idx < len(speed_fracs):
            speed_pct = f"{speed_fracs[longitudinal_idx] * 100:.0f}%"
        else:
            speed_pct = "N/A"

        # Individual metric scores for best proposal
        multi = self._scorer._multi_metrics
        weighted = self._scorer._weighted_metrics
        score_parts = []
        if multi is not None:
            score_parts.append(
                f"collision: {multi[MultiMetricIndex.NO_COLLISION, best_idx]:.1f}, "
                f"drivable: {multi[MultiMetricIndex.DRIVABLE_AREA, best_idx]:.1f}, "
                f"direction: {multi[MultiMetricIndex.DRIVING_DIRECTION, best_idx]:.1f}"
            )
        if weighted is not None:
            score_parts.append(
                f"progress: {weighted[WeightedMetricIndex.PROGRESS, best_idx]:.2f}, "
                f"TTC: {weighted[WeightedMetricIndex.TTC, best_idx]:.1f}, "
                f"comfort: {weighted[WeightedMetricIndex.COMFORTABLE, best_idx]:.1f}"
            )

        best_score = float(proposal_scores[best_idx])
        score_desc = " | ".join(score_parts)

        self._step_reasoning.append(
            f"[Selection] Selected proposal #{best_idx} "
            f"(lateral: {lateral_label}, speed: {speed_pct} of limit). "
            f"Scores -- {score_desc}. "
            f"Total score: {best_score:.4f} (best among all proposals)."
        )

        # --- Rejected alternatives reasoning ---
        self._add_rejected_alternatives_reasoning(best_idx, proposal_scores, n_lateral, n_longitudinal)

    def _add_rejected_alternatives_reasoning(
        self,
        best_idx: int,
        proposal_scores: np.ndarray,
        n_lateral: int,
        n_longitudinal: int,
    ) -> None:
        """Explain why the top 2-3 rejected proposals were not selected."""
        multi = self._scorer._multi_metrics
        weighted = self._scorer._weighted_metrics
        speed_fracs = self._idm_policies._speed_limit_fractions

        # Sort proposals by score descending, skip the best
        sorted_indices = np.argsort(proposal_scores)[::-1]
        rejected_descs = []

        for idx in sorted_indices:
            idx = int(idx)
            if idx == best_idx:
                continue
            if len(rejected_descs) >= 3:
                break

            lat_idx = idx // n_longitudinal
            lon_idx = idx % n_longitudinal
            lat_label = self._get_lateral_label(lat_idx)
            spd_pct = f"{speed_fracs[lon_idx] * 100:.0f}%" if lon_idx < len(speed_fracs) else "N/A"

            # Identify failure reasons
            failures = []
            if multi is not None:
                if multi[MultiMetricIndex.NO_COLLISION, idx] < 0.5:
                    failures.append("collision risk")
                if multi[MultiMetricIndex.DRIVABLE_AREA, idx] < 0.5:
                    failures.append("outside drivable area")
                if multi[MultiMetricIndex.DRIVING_DIRECTION, idx] < 0.5:
                    failures.append("wrong driving direction")

            if failures:
                reason = ", ".join(failures)
                rejected_descs.append(
                    f"#{idx} ({lat_label}, {spd_pct}): rejected \u2014 {reason}"
                )
            else:
                # No safety failure but lower overall score
                score_diff = float(proposal_scores[best_idx] - proposal_scores[idx])
                rejected_descs.append(
                    f"#{idx} ({lat_label}, {spd_pct}): lower score by {score_diff:.4f}"
                )

        if rejected_descs:
            self._step_reasoning.append(
                f"[Rejected Alternatives] {'. '.join(rejected_descs)}."
            )

    def _extract_emergency_brake_reasoning(
        self,
        ego_state,
        proposal_scores: np.ndarray,
    ) -> None:
        """Extract detailed reasoning when emergency brake is triggered."""
        best_proposal_idx = int(np.argmax(proposal_scores))
        ego_speed = float(ego_state.dynamic_car_state.speed)

        # Determine infraction type and time-to-infraction
        infraction_type = getattr(self._emergency_brake, '_infraction', 'unknown')
        time_to_infraction = float('inf')
        try:
            if infraction_type == "ttc":
                time_to_infraction = self._scorer.time_to_ttc_infraction(best_proposal_idx)
            elif infraction_type == "collision":
                time_to_infraction = self._scorer.time_to_at_fault_collision(best_proposal_idx)
        except (AttributeError, IndexError):
            pass

        tti_str = f"Time to infraction: {time_to_infraction:.1f}s. " if time_to_infraction < float('inf') else ""

        # Count proposals with safety violations
        multi = self._scorer._multi_metrics
        safety_str = ""
        if multi is not None:
            # A proposal fails safety if any multiplicative metric is 0
            multiplicative_product = np.prod(multi, axis=0)
            unsafe_count = int(np.sum(multiplicative_product < 0.5))
            n_total = multi.shape[1]
            safety_str = f" {unsafe_count}/{n_total} proposals had safety violations."

        self._step_reasoning.append(
            f"[Emergency] Emergency brake applied due to imminent {infraction_type} risk. "
            f"{tti_str}Ego speed: {ego_speed:.1f} m/s.{safety_str}"
        )

    def _get_lateral_description(self) -> str:
        """Build human-readable lateral path description."""
        parts = ["centerline (0m)"]
        for offset in self._lateral_offsets_config:
            if offset < 0:
                parts.append(f"left ({offset:.1f}m)")
            else:
                parts.append(f"right (+{offset:.1f}m)")
        return ", ".join(parts)

    def _get_lateral_label(self, lateral_idx: int) -> str:
        """Get human-readable label for a lateral path index."""
        if lateral_idx == 0:
            return "centerline"
        offsets = self._lateral_offsets_config
        if lateral_idx - 1 < len(offsets):
            offset = offsets[lateral_idx - 1]
            direction = "left" if offset < 0 else "right"
            return f"{direction} ({offset:+.1f}m)"
        return f"path #{lateral_idx}"

    def _get_speed_fraction_description(self) -> str:
        """Build speed fraction description from IDM policies."""
        fracs = self._idm_policies._speed_limit_fractions
        pcts = [f"{f * 100:.0f}%" for f in fracs]
        return ", ".join(pcts) + " of speed limit"
