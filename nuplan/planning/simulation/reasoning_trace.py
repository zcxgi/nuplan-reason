"""
Data structures for reasoning trace collection during planning.

PlanningReasoning captures IDM-based planner reasoning (step-by-step propagation).
Implements to_concise_text() and to_detailed_text() for polymorphic use by the callback.
"""
from dataclasses import dataclass, field
from math import sqrt
from typing import List, Optional

# Maximum number of nearby objects to include in reasoning text
MAX_NEARBY_OBJECTS = 8


# ---------------------------------------------------------------------------
# Scene objects (nearby object details for richer scene context)
# ---------------------------------------------------------------------------

@dataclass
class NearbyObject:
    """A detected object near the ego vehicle."""
    object_type: str      # "vehicle", "pedestrian", "bicycle", "traffic_cone", etc.
    relative_x: float     # meters, forward=positive, backward=negative
    relative_y: float     # meters, left=positive, right=negative
    distance: float       # Euclidean distance in meters
    speed: float          # m/s (velocity magnitude)
    length: float = 0.0   # meters (bounding box)
    width: float = 0.0    # meters (bounding box)


# ---------------------------------------------------------------------------
# IDM-based reasoning (used by ReasoningIDMPlanner)
# ---------------------------------------------------------------------------

@dataclass
class StepReasoning:
    """Reasoning data for a single IDM planning timestep."""
    step_index: int
    time_offset: float  # seconds from current time

    # Leading object info
    leading_object_type: str  # "vehicle", "red_light", "free_road"
    relative_distance: float  # meters to leading object
    lead_velocity: float  # m/s

    # IDM computation
    desired_gap: float  # s* in meters
    actual_gap: float  # s_alpha in meters
    computed_acceleration: float  # m/s^2 (clamped)

    # Ego state after this step
    ego_velocity: float  # m/s

    # IDM formula decomposition: desired_gap = min_gap + headway_term + interaction_term
    # Exposing these separately lets the reasoning text show why the planner accelerated or braked,
    # not just the final computed gap — making the "why" interpretable in training demonstrations.
    min_gap: float = 0.0          # s_0: static minimum gap [m]
    headway_term: float = 0.0     # v * T: speed-dependent following gap [m]
    interaction_term: float = 0.0  # v*(v-v_lead)/(2*sqrt(a*b)): closing speed gap [m]


# ---------------------------------------------------------------------------
# Step grouping (reduce per-step redundancy in text output)
# ---------------------------------------------------------------------------

@dataclass
class _StepGroup:
    """A group of consecutive planning steps with similar behavior."""
    start_time: float
    end_time: float
    num_steps: int
    leading_object_type: str
    min_distance: float
    max_distance: float
    avg_acceleration: float
    min_lead_velocity: float
    max_lead_velocity: float
    end_ego_velocity: float  # ego velocity after last step in group
    avg_desired_gap: float
    avg_actual_gap: float
    # IDM formula components (averaged, for detailed mode)
    avg_min_gap: float = 0.0
    avg_headway_term: float = 0.0
    avg_interaction_term: float = 0.0


def _group_steps(steps: List[StepReasoning], accel_threshold: float = 0.3) -> List[_StepGroup]:
    """
    Group consecutive steps with same leading object type and similar acceleration.
    Reduces ~50 steps to ~5-10 meaningful behavioral phases.
    """
    if not steps:
        return []

    groups: List[_StepGroup] = []
    current: List[StepReasoning] = [steps[0]]

    for step in steps[1:]:
        prev = current[-1]
        same_type = step.leading_object_type == current[0].leading_object_type
        similar_accel = abs(step.computed_acceleration - prev.computed_acceleration) < accel_threshold

        if same_type and similar_accel:
            current.append(step)
        else:
            groups.append(_make_group(current))
            current = [step]

    if current:
        groups.append(_make_group(current))

    return groups


def _make_group(steps: List[StepReasoning]) -> _StepGroup:
    """Create a group summary from consecutive steps."""
    n = len(steps)
    return _StepGroup(
        start_time=steps[0].time_offset,
        end_time=steps[-1].time_offset,
        num_steps=n,
        leading_object_type=steps[0].leading_object_type,
        min_distance=min(s.relative_distance for s in steps),
        max_distance=max(s.relative_distance for s in steps),
        avg_acceleration=sum(s.computed_acceleration for s in steps) / n,
        min_lead_velocity=min(s.lead_velocity for s in steps),
        max_lead_velocity=max(s.lead_velocity for s in steps),
        end_ego_velocity=steps[-1].ego_velocity,
        avg_desired_gap=sum(s.desired_gap for s in steps) / n,
        avg_actual_gap=sum(s.actual_gap for s in steps) / n,
        avg_min_gap=sum(s.min_gap for s in steps) / n,
        avg_headway_term=sum(s.headway_term for s in steps) / n,
        avg_interaction_term=sum(s.interaction_term for s in steps) / n,
    )


def _format_nearby_object(obj: NearbyObject) -> str:
    """Format a single nearby object for concise text output."""
    # Lateral direction
    if abs(obj.relative_y) < 1.0:
        lat = ""
    elif obj.relative_y > 0:
        lat = "-left"
    else:
        lat = "-right"

    # Longitudinal direction
    if obj.relative_x > 1.0:
        lon = "ahead"
    elif obj.relative_x < -1.0:
        lon = "behind"
    else:
        lon = "beside"

    direction = f"{lon}{lat}"

    # Speed
    speed_str = "stationary" if obj.speed < 0.1 else f"{obj.speed:.1f} m/s"

    # Size for vehicles
    size_str = ""
    if obj.length > 0.1 and obj.width > 0.1 and obj.object_type in ("vehicle", "bicycle"):
        size_str = f", {obj.length:.1f}\u00d7{obj.width:.1f}m"

    type_name = obj.object_type.replace("_", " ").capitalize()
    return f"{type_name} {obj.distance:.1f}m {direction} ({speed_str}{size_str})"


@dataclass
class PlanningReasoning:
    """Complete reasoning trace for one IDM-based planning call."""
    # Route info
    target_velocity: float  # m/s (speed limit or target)
    route_found: bool
    num_route_segments: int

    # Scene context
    num_detected_objects: int
    num_red_lights: int
    initial_ego_velocity: float  # m/s

    # Per-step reasoning
    steps: List[StepReasoning] = field(default_factory=list)

    # Nearby object details (sorted by distance, top-K)
    nearby_objects: List[NearbyObject] = field(default_factory=list)

    # Red light details (descriptive strings)
    red_light_details: List[str] = field(default_factory=list)

    def to_concise_text(
        self,
        goal_distance_x: float = 0.0,
        goal_distance_y: float = 0.0,
    ) -> str:
        """Format as concise natural language reasoning text with grouped steps."""
        lines = ["<REASONING>"]

        # Route summary
        goal_str = ""
        if abs(goal_distance_x) > 1.0 or abs(goal_distance_y) > 1.0:
            goal_str = f" toward destination (~{goal_distance_x:.1f}m forward, {goal_distance_y:.1f}m left)"
        route_status = "found" if self.route_found else "partial (best-effort)"
        lines.append(
            f"[Route] Following planned lane sequence{goal_str}. "
            f"{self.num_route_segments} lane segments, route {route_status}. "
            f"Target speed: {self.target_velocity:.1f} m/s."
        )

        # Scene summary with red light distance
        red_str = ""
        if self.num_red_lights > 0:
            red_dists = [
                s.relative_distance for s in self.steps
                if s.leading_object_type == "red_light"
            ]
            if red_dists:
                red_str = f" {self.num_red_lights} red light(s) on route (~{min(red_dists):.0f}m ahead)."
            else:
                red_str = f" {self.num_red_lights} red light(s) on route."
        lines.append(
            f"[Scene] {self.num_detected_objects} objects within detection range.{red_str} "
            f"Current speed: {self.initial_ego_velocity:.1f} m/s."
        )

        # Nearby objects (richer scene detail)
        if self.nearby_objects:
            obj_strs = [
                _format_nearby_object(obj)
                for obj in self.nearby_objects[:MAX_NEARBY_OBJECTS]
            ]
            lines.append(f"[Nearby Objects] {', '.join(obj_strs)}.")

        # Grouped step reasoning (reduces ~50 steps to ~5-10 phases)
        groups = _group_steps(self.steps)
        prev_velocity = self.initial_ego_velocity

        for group in groups:
            if group.num_steps > 1:
                t_range = f"t={group.start_time:.1f}-{group.end_time:.1f}s"
                step_count = f", {group.num_steps} steps"
            else:
                t_range = f"t={group.start_time:.1f}s"
                step_count = ""

            # Leading object description
            if group.leading_object_type == "free_road":
                lead_str = "Free road ahead"
            elif group.leading_object_type == "red_light":
                if group.num_steps > 1:
                    lead_str = f"Red light at {group.max_distance:.1f}-{group.min_distance:.1f}m"
                else:
                    lead_str = f"Red light at {group.min_distance:.1f}m"
            else:
                if group.num_steps > 1:
                    dist_str = f"{group.max_distance:.1f}-{group.min_distance:.1f}m"
                else:
                    dist_str = f"{group.min_distance:.1f}m"
                if abs(group.min_lead_velocity - group.max_lead_velocity) < 0.5:
                    vel_str = f"{group.min_lead_velocity:.1f}"
                else:
                    vel_str = f"{group.min_lead_velocity:.1f}-{group.max_lead_velocity:.1f}"
                lead_str = f"Vehicle at {dist_str} ({vel_str} m/s)"

            # Action description
            acc = group.avg_acceleration
            if acc > 0.1:
                action = f"Accelerate +{acc:.2f} m/s^2"
            elif acc < -0.1:
                action = f"Decelerate {acc:.2f} m/s^2"
            else:
                action = f"Maintain speed ({acc:+.2f} m/s^2)"
            if group.num_steps > 1:
                action += " avg"

            speed_str = f"Speed: {prev_velocity:.1f} \u2192 {group.end_ego_velocity:.1f} m/s."

            # Gap analysis (non-free-road only)
            gap_str = ""
            if group.leading_object_type != "free_road" and group.avg_desired_gap > 0:
                gap_ratio = group.avg_actual_gap / max(group.avg_desired_gap, 0.01)
                if gap_ratio > 1.5:
                    gap_qual = "Gap comfortable"
                elif gap_ratio > 1.0:
                    gap_qual = "Gap adequate"
                else:
                    gap_qual = "Gap tight"
                gap_str = f" {gap_qual} ({group.avg_actual_gap:.1f}m vs {group.avg_desired_gap:.1f}m needed)."

            lines.append(
                f"[{t_range}{step_count}] {lead_str}.{gap_str} {action}. {speed_str}"
            )
            prev_velocity = group.end_ego_velocity

        # Summary
        if self.steps:
            v_start = self.initial_ego_velocity
            v_end = self.steps[-1].ego_velocity
            if v_end > v_start + 0.5:
                trend = f"Accelerated from {v_start:.1f} to {v_end:.1f} m/s"
            elif v_end < v_start - 0.5:
                trend = f"Decelerated from {v_start:.1f} to {v_end:.1f} m/s"
            else:
                trend = f"Maintained speed around {(v_start + v_end) / 2:.1f} m/s"

            # Dominant scenario from groups
            if groups:
                type_counts: dict = {}
                for g in groups:
                    type_counts[g.leading_object_type] = (
                        type_counts.get(g.leading_object_type, 0) + g.num_steps
                    )
                dominant = max(type_counts, key=type_counts.get)
            else:
                dominant = "free_road"

            if dominant == "free_road":
                context = "Free road driving"
            elif dominant == "red_light":
                context = "Responding to red traffic light"
            else:
                context = "Following lead vehicle"

            lines.append(f"[Summary] {context}. {trend}.")

        lines.append("</REASONING>")
        return "\n".join(lines)

    def to_detailed_text(
        self,
        goal_distance_x: float = 0.0,
        goal_distance_y: float = 0.0,
    ) -> str:
        """Format as detailed chain-of-thought reasoning text with grouped phases."""
        lines = ["<REASONING>"]
        lines.append(
            "I need to plan my trajectory for the next 5 seconds. "
            "Let me analyze the current driving situation step by step."
        )

        # \u2500\u2500 Perception & Route \u2500\u2500
        lines.append("")
        lines.append("**Perception & Route:**")

        # Destination
        if abs(goal_distance_x) > 1.0 or abs(goal_distance_y) > 1.0:
            lat_dir = "left" if goal_distance_y >= 0 else "right"
            lines.append(
                f"My destination is approximately {goal_distance_x:.0f}m ahead and "
                f"{abs(goal_distance_y):.0f}m to the {lat_dir}."
            )

        # Route
        route_quality = (
            "successfully planned" if self.route_found
            else "only partially found (using best-effort path)"
        )
        lines.append(
            f"My route consists of {self.num_route_segments} lane segments and was {route_quality}. "
            f"The target speed for this road is {self.target_velocity:.1f} m/s."
        )

        # Scene
        obj_str = f"I detect {self.num_detected_objects} objects in my surroundings."
        if self.num_red_lights > 0:
            red_dists = [
                s.relative_distance for s in self.steps
                if s.leading_object_type == "red_light"
            ]
            if red_dists:
                obj_str += (
                    f" Crucially, {self.num_red_lights} red traffic light(s) are present on my route "
                    f"(~{min(red_dists):.0f}m ahead), which I must respect."
                )
            else:
                obj_str += (
                    f" Crucially, {self.num_red_lights} red traffic light(s) are present on my route, "
                    "which I must respect."
                )
        lines.append(f"{obj_str} My current speed is {self.initial_ego_velocity:.1f} m/s.")

        # Nearby objects detail
        if self.nearby_objects:
            lines.append("")
            lines.append("**Nearby Objects:**")
            for obj in self.nearby_objects[:MAX_NEARBY_OBJECTS]:
                # Direction
                if abs(obj.relative_y) < 1.0:
                    lat_desc = ""
                elif obj.relative_y > 0:
                    lat_desc = f", {abs(obj.relative_y):.1f}m to the left"
                else:
                    lat_desc = f", {abs(obj.relative_y):.1f}m to the right"

                if obj.relative_x > 1.0:
                    lon_desc = f"{obj.relative_x:.1f}m ahead"
                elif obj.relative_x < -1.0:
                    lon_desc = f"{abs(obj.relative_x):.1f}m behind"
                else:
                    lon_desc = "beside ego"

                speed_desc = "stationary" if obj.speed < 0.1 else f"moving at {obj.speed:.1f} m/s"
                size_desc = ""
                if obj.length > 0.1 and obj.width > 0.1:
                    size_desc = f" ({obj.length:.1f}m \u00d7 {obj.width:.1f}m)"

                type_name = obj.object_type.replace("_", " ").capitalize()
                lines.append(f"- {type_name}: {lon_desc}{lat_desc}, {speed_desc}{size_desc}")

        # \u2500\u2500 Grouped step-by-step reasoning \u2500\u2500
        lines.append("")
        lines.append("**Step-by-step Planning:**")

        groups = _group_steps(self.steps)
        prev_velocity = self.initial_ego_velocity

        for i, group in enumerate(groups):
            lines.append("")
            phase_num = i + 1
            if group.num_steps > 1:
                t_range = f"t={group.start_time:.1f}-{group.end_time:.1f}s"
            else:
                t_range = f"t={group.start_time:.1f}s"

            if group.leading_object_type == "free_road":
                lines.append(
                    f"Phase {phase_num} ({t_range}, {group.num_steps} steps): "
                    f"No obstacles in my planned path ahead. The road is clear."
                )
                speed_ratio = prev_velocity / max(self.target_velocity, 0.01)
                if speed_ratio < 0.9:
                    lines.append(
                        f"My current speed ({prev_velocity:.1f} m/s) is below the target "
                        f"({self.target_velocity:.1f} m/s), so I should accelerate."
                    )
                elif speed_ratio > 1.05:
                    lines.append(
                        f"My current speed ({prev_velocity:.1f} m/s) exceeds the target "
                        f"({self.target_velocity:.1f} m/s), so I ease off the throttle."
                    )
                else:
                    lines.append(
                        f"My speed ({prev_velocity:.1f} m/s) is close to the target "
                        f"({self.target_velocity:.1f} m/s), so I maintain my current pace."
                    )

            elif group.leading_object_type == "red_light":
                if group.num_steps > 1:
                    dist_str = f"{group.max_distance:.1f}-{group.min_distance:.1f}m"
                else:
                    dist_str = f"{group.min_distance:.1f}m"
                lines.append(
                    f"Phase {phase_num} ({t_range}, {group.num_steps} steps): "
                    f"A red traffic light is {dist_str} ahead. I must stop before the intersection."
                )
                if group.avg_desired_gap > 0:
                    gap_ratio = group.avg_actual_gap / max(group.avg_desired_gap, 0.01)
                    if gap_ratio < 1.0:
                        lines.append(
                            f"The average gap ({group.avg_actual_gap:.1f}m) is less than the safe stopping "
                            f"distance ({group.avg_desired_gap:.1f}m). I need to brake."
                        )
                    else:
                        lines.append(
                            f"The gap ({group.avg_actual_gap:.1f}m) is sufficient relative to the required "
                            f"stopping distance ({group.avg_desired_gap:.1f}m)."
                        )
                if prev_velocity < 0.1:
                    lines.append("I am already stopped, waiting for the light to change.")

            else:  # vehicle
                if group.num_steps > 1:
                    dist_str = f"{group.max_distance:.1f}-{group.min_distance:.1f}m"
                else:
                    dist_str = f"{group.min_distance:.1f}m"
                if abs(group.min_lead_velocity - group.max_lead_velocity) < 0.5:
                    speed_desc = (
                        "stationary" if group.max_lead_velocity < 0.1
                        else f"moving at {group.min_lead_velocity:.1f} m/s"
                    )
                else:
                    speed_desc = (
                        f"moving at {group.min_lead_velocity:.1f}-{group.max_lead_velocity:.1f} m/s"
                    )
                lines.append(
                    f"Phase {phase_num} ({t_range}, {group.num_steps} steps): "
                    f"A lead vehicle is {dist_str} ahead, {speed_desc}."
                )

                # Gap analysis with IDM formula breakdown
                if group.avg_desired_gap > 0:
                    if group.avg_min_gap > 0 or group.avg_headway_term > 0:
                        lines.append(
                            f"Safe following gap = {group.avg_min_gap:.1f}m (minimum) + "
                            f"{group.avg_headway_term:.1f}m (speed \u00d7 headway) + "
                            f"{group.avg_interaction_term:.1f}m (closing speed correction) = "
                            f"{group.avg_desired_gap:.1f}m."
                        )
                    else:
                        lines.append(
                            f"My safe following distance is {group.avg_desired_gap:.1f}m."
                        )

                    gap_ratio = group.avg_actual_gap / max(group.avg_desired_gap, 0.01)
                    lines.append(
                        f"The actual gap is {group.avg_actual_gap:.1f}m."
                    )
                    if gap_ratio > 1.5:
                        lines.append(
                            "The gap is comfortable \u2014 well above the required distance."
                        )
                    elif gap_ratio > 1.0:
                        lines.append(
                            "The gap is adequate but not large. I will proceed cautiously."
                        )
                    else:
                        lines.append(
                            "The gap is tighter than desired. I need to slow down to restore "
                            "a safe following distance."
                        )

            # Action & result
            acc = group.avg_acceleration
            if acc > 0.1:
                action_desc = f"Applying throttle: avg acceleration = +{acc:.2f} m/s^2"
            elif acc < -0.1:
                action_desc = f"Applying brake: avg deceleration = {acc:.2f} m/s^2"
            else:
                action_desc = f"Holding steady: avg acceleration = {acc:+.2f} m/s^2"

            lines.append(
                f"{action_desc}. "
                f"Speed: {prev_velocity:.1f} \u2192 {group.end_ego_velocity:.1f} m/s."
            )

            prev_velocity = group.end_ego_velocity

        # \u2500\u2500 Decision summary \u2500\u2500
        lines.append("")
        lines.append("**Decision Summary:**")

        if self.steps:
            v_start = self.initial_ego_velocity
            v_end = self.steps[-1].ego_velocity

            # Describe scenario from groups
            if groups:
                type_counts: dict = {}
                for g in groups:
                    type_counts[g.leading_object_type] = (
                        type_counts.get(g.leading_object_type, 0) + g.num_steps
                    )
                dominant = max(type_counts, key=type_counts.get)

                # Check if mixed scenario
                active_types = [t for t, c in type_counts.items() if c > 2]
                if len(active_types) > 1:
                    type_descs = []
                    for t in active_types:
                        if t == "free_road":
                            type_descs.append("free-road driving")
                        elif t == "red_light":
                            type_descs.append("responding to red light")
                        else:
                            type_descs.append("following a lead vehicle")
                    context_desc = f"a mixed scenario: {' then '.join(type_descs)}"
                else:
                    if dominant == "free_road":
                        context_desc = "a free-road driving scenario with no immediate obstacles"
                    elif dominant == "red_light":
                        context_desc = "a red traffic light requiring me to stop"
                    else:
                        context_desc = "a car-following scenario behind a lead vehicle"
            else:
                context_desc = "a planning scenario"

            if v_end > v_start + 0.5:
                trend_desc = (
                    f"I accelerated from {v_start:.1f} to {v_end:.1f} m/s "
                    f"over the planning horizon"
                )
            elif v_end < v_start - 0.5:
                trend_desc = (
                    f"I decelerated from {v_start:.1f} to {v_end:.1f} m/s "
                    f"to maintain safety"
                )
            else:
                avg = (v_start + v_end) / 2
                trend_desc = f"I maintained a steady speed around {avg:.1f} m/s"

            lines.append(f"This is {context_desc}. {trend_desc}.")

        lines.append("</REASONING>")
        return "\n".join(lines)
