"""
Simple matplotlib-based visualization renderer for simulation callbacks.
"""
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPolygon, RegularPolygon

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.geometry.compute import principal_value
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.observation.observation_type import CameraChannel, DetectionsTracks
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.visualization.abstract_visualization import AbstractVisualization

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tracked-object rendering styles
# ---------------------------------------------------------------------------
_OBJECT_TYPE_STYLE: Dict[TrackedObjectType, Tuple[str, str, int]] = {
    TrackedObjectType.VEHICLE: ('#2ecc71', 'Vehicle', 0),
    TrackedObjectType.PEDESTRIAN: ('#e74c3c', 'Pedestrian', 3),
    TrackedObjectType.BICYCLE: ('#f39c12', 'Bicycle', 4),
    TrackedObjectType.TRAFFIC_CONE: ('#e67e22', 'Traffic Cone', 3),
    TrackedObjectType.BARRIER: ('#9b59b6', 'Barrier', 6),
    TrackedObjectType.CZONE_SIGN: ('#1abc9c', 'CZone Sign', 5),
    TrackedObjectType.GENERIC_OBJECT: ('#95a5a6', 'Generic', 8),
    TrackedObjectType.EGO: ('#3498db', 'Ego', 0),
}

# ---------------------------------------------------------------------------
# Map layer rendering styles
# ---------------------------------------------------------------------------
_MAP_POLYGON_STYLE: Dict[SemanticMapLayer, Tuple[str, str, float, int, float]] = {
    SemanticMapLayer.ROADBLOCK: ('#e8e8e8', '#d0d0d0', 0.45, 0, 0.3),
    SemanticMapLayer.ROADBLOCK_CONNECTOR: ('#e0e0e0', '#d0d0d0', 0.35, 0, 0.2),
    SemanticMapLayer.INTERSECTION: ('#d4e6f1', '#b0c4d8', 0.5, 1, 0.4),
    SemanticMapLayer.LANE: ('#d5d8dc', '#ffffff', 0.6, 1, 0.5),
    SemanticMapLayer.LANE_CONNECTOR: ('#dee2e6', '#c0c0c0', 0.4, 1, 0.3),
    SemanticMapLayer.CROSSWALK: ('#f9e79f', '#d4ac0d', 0.6, 2, 0.6),
    SemanticMapLayer.WALKWAYS: ('#d5f5e3', '#82e0aa', 0.4, 1, 0.3),
    SemanticMapLayer.STOP_LINE: ('#f5b7b1', '#e74c3c', 0.6, 2, 0.8),
    SemanticMapLayer.CARPARK_AREA: ('#d2b4de', '#8e44ad', 0.3, 0, 0.3),
}

_MAP_QUERY_LAYERS: List[SemanticMapLayer] = [
    SemanticMapLayer.ROADBLOCK,
    SemanticMapLayer.ROADBLOCK_CONNECTOR,
    SemanticMapLayer.INTERSECTION,
    SemanticMapLayer.LANE,
    SemanticMapLayer.LANE_CONNECTOR,
    SemanticMapLayer.WALKWAYS,
    SemanticMapLayer.CARPARK_AREA,
    SemanticMapLayer.CROSSWALK,
    SemanticMapLayer.STOP_LINE,
]

# ---------------------------------------------------------------------------
# Camera layout  (two rows, spatially arranged around the vehicle)
#
#   Row 0 – front arc  (left to right):  L0    F0    R0    R1
#   Row 1 – rear  arc  (left to right):  L1    L2    B0    R2
# ---------------------------------------------------------------------------
_CAMERA_ROW_0: List[Tuple[CameraChannel, str]] = [
    (CameraChannel.CAM_L0, "CAM_L0  (Front-Left)"),
    (CameraChannel.CAM_F0, "CAM_F0  (Front)"),
    (CameraChannel.CAM_R0, "CAM_R0  (Front-Right)"),
    (CameraChannel.CAM_R1, "CAM_R1  (Right)"),
]
_CAMERA_ROW_1: List[Tuple[CameraChannel, str]] = [
    (CameraChannel.CAM_L1, "CAM_L1  (Left)"),
    (CameraChannel.CAM_L2, "CAM_L2  (Rear-Left)"),
    (CameraChannel.CAM_B0, "CAM_B0  (Rear)"),
    (CameraChannel.CAM_R2, "CAM_R2  (Rear-Right)"),
]

_ALL_CAMERA_CHANNELS: List[CameraChannel] = [
    ch for ch, _ in _CAMERA_ROW_0 + _CAMERA_ROW_1
]


def _rear_axle_xy_heading(state: Any) -> Tuple[float, float, float]:
    """World rear-axle pose for EgoState or StateSE2 trajectory samples."""
    if hasattr(state, "rear_axle"):
        ra = state.rear_axle
        return float(ra.x), float(ra.y), float(ra.heading)
    return float(state.x), float(state.y), float(state.heading)


def _align_rear_axle_polyline_to_anchor(
    trajectory: List[Any],
    anchor_x: float,
    anchor_y: float,
    anchor_heading: float,
) -> Tuple[List[float], List[float]]:
    """
    Apply rigid SE(2) in the plane so the first polyline point matches the anchor rear-axle pose.

    In open_loop_boxes, ego pose is replayed from logs while IDM/PDM/MOBIL planners seed their
    trajectory from a lane-centerline-projected state — creating a positional offset between the
    ego box and the planned polyline in the BEV render. This transform removes that offset so the
    visualization correctly shows the planned path relative to the actual ego position.
    """
    if not trajectory:
        return [], []
    fx, fy, fh = _rear_axle_xy_heading(trajectory[0])
    dh = principal_value(anchor_heading - fh)
    c, s = float(np.cos(dh)), float(np.sin(dh))
    xs: List[float] = []
    ys: List[float] = []
    for p in trajectory:
        px, py, _ = _rear_axle_xy_heading(p)
        rx, ry = px - fx, py - fy
        xs.append(c * rx - s * ry + anchor_x)
        ys.append(s * rx + c * ry + anchor_y)
    return xs, ys


# ---------------------------------------------------------------------------
# Shape-drawing helpers
# ---------------------------------------------------------------------------

def _oriented_box_corners(cx, cy, heading, hl, hw):
    c, s = np.cos(heading), np.sin(heading)
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([cx, cy])


def _draw_oriented_box(ax, box: OrientedBox, color,
                       alpha=0.55, edgecolor='black', linewidth=0.8, label=None):
    corners = _oriented_box_corners(box.center.x, box.center.y,
                                    box.center.heading,
                                    box.half_length, box.half_width)
    ax.add_patch(MplPolygon(corners, closed=True, facecolor=color,
                             edgecolor=edgecolor, linewidth=linewidth,
                             alpha=alpha, label=label, zorder=4))


def _draw_triangle(ax, cx, cy, heading, size, color,
                   inverted=False, alpha=0.65, label=None):
    h, w = size, size * 0.7
    if inverted:
        local = np.array([[-h/2, 0], [h/2, -w/2], [h/2, w/2]])
    else:
        local = np.array([[h/2, 0], [-h/2, w/2], [-h/2, -w/2]])
    c, s = np.cos(heading), np.sin(heading)
    world = local @ np.array([[c, s], [-s, c]]) + np.array([cx, cy])
    ax.add_patch(MplPolygon(world, closed=True, facecolor=color,
                             edgecolor='black', linewidth=0.6,
                             alpha=alpha, label=label, zorder=4))


def _draw_regular_polygon(ax, cx, cy, heading, radius, nv, color,
                          alpha=0.65, label=None):
    ax.add_patch(RegularPolygon((cx, cy), numVertices=nv, radius=radius,
                                orientation=heading, facecolor=color,
                                edgecolor='black', linewidth=0.6,
                                alpha=alpha, label=label, zorder=4))


# ---------------------------------------------------------------------------
# Main visualisation class
# ---------------------------------------------------------------------------

class SimpleMatplotlibVisualization(AbstractVisualization):
    """
    Renders per-frame visualisation:
      * 8 camera images (2 rows x 4 columns)
      * BEV map with agents, trajectory, and map layers
      * Simulation info panel
    """

    def __init__(
        self,
        output_dir: str = "simulation_visualization",
        figure_size: tuple = (20, 16),
        save_every_n_steps: int = 1,
        show_plot: bool = False,
        map_radius: float = 80.0,
        render_video: bool = True,
        video_fps: float = 10.0,
        planner_name: Optional[str] = None,
        align_planned_trajectory_to_ego: bool = True,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.figure_size = figure_size
        self.save_every_n_steps = save_every_n_steps
        self.show_plot = show_plot
        self.map_radius = map_radius
        self.render_video = render_video
        self.video_fps = video_fps
        self.planner_name = planner_name
        self.align_planned_trajectory_to_ego = align_planned_trajectory_to_ego

        self.scenario: Optional[AbstractScenario] = None
        self.map_api: Optional[AbstractMap] = None
        self.ego_state: Optional[EgoState] = None
        self.trajectory: Optional[List[StateSE2]] = None
        self.observations: Any = None
        self._legend_labels_added: set = set()
        self._cameras_available: bool = True

        # ----- figure layout (GridSpec) -----
        #   row 0 : cam_row_0  (4 cameras – front arc)
        #   row 1 : cam_row_1  (4 cameras – rear arc)
        #   row 2 : map (cols 0-2)  |  info (col 3)
        self.fig = plt.figure(figsize=figure_size)
        gs = gridspec.GridSpec(
            3, 4, figure=self.fig,
            height_ratios=[1, 1, 2.5],
            hspace=0.22, wspace=0.08,
        )

        # camera axes – row 0 (front arc)
        self.ax_cam_row0: List[plt.Axes] = []
        for i in range(4):
            ax = self.fig.add_subplot(gs[0, i])
            ax.axis('off')
            self.ax_cam_row0.append(ax)

        # camera axes – row 1 (rear arc)
        self.ax_cam_row1: List[plt.Axes] = []
        for i in range(4):
            ax = self.fig.add_subplot(gs[1, i])
            ax.axis('off')
            self.ax_cam_row1.append(ax)

        # map (bottom, 3 cols)
        self.ax_map = self.fig.add_subplot(gs[2, 0:3])
        # info (bottom-right, 1 col)
        self.ax_info = self.fig.add_subplot(gs[2, 3])
        self.ax_info.axis('off')

        if not show_plot:
            plt.ioff()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _trajectory_map_xy(self, trajectory: List[Any]) -> Tuple[List[float], List[float]]:
        """Map-frame polyline for rendering; optionally anchor first point to the simulated ego."""
        if not trajectory:
            return [], []
        if self.align_planned_trajectory_to_ego and self.ego_state is not None:
            ra = self.ego_state.rear_axle
            return _align_rear_axle_polyline_to_anchor(
                trajectory, float(ra.x), float(ra.y), float(ra.heading)
            )
        return (
            [s.rear_axle.x if hasattr(s, "rear_axle") else s.x for s in trajectory],
            [s.rear_axle.y if hasattr(s, "rear_axle") else s.y for s in trajectory],
        )

    def _init_map_axes(self, title: str = "Simulation") -> None:
        self.ax_map.set_facecolor('#3d3d3d')
        self.ax_map.set_title(f"Scenario: {title}", fontsize=10)
        self.ax_map.set_xlabel("X [m]")
        self.ax_map.set_ylabel("Y [m]")
        self.ax_map.grid(True, alpha=0.15, color='white', zorder=0)
        self.ax_map.set_aspect('equal')

    def _unique_label(self, label: str) -> Optional[str]:
        if label in self._legend_labels_added:
            return None
        self._legend_labels_added.add(label)
        return label

    @staticmethod
    def _safe_filename_token(value: str) -> str:
        """Return a filename-safe token while preserving readability."""
        return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value)

    def _extract_launch_timestamp(self) -> Optional[str]:
        """Extract launcher timestamp (e.g. 20260401_093015) from environment or output path."""
        exp_root = os.getenv("NUPLAN_EXP_ROOT")
        if exp_root:
            token = Path(exp_root).name
            if token:
                return token

        # Fallback: .../<launch_timestamp>/exp/simulation/<setup>/...
        output_parts = self.output_dir.parts
        if "exp" in output_parts:
            exp_idx = output_parts.index("exp")
            if exp_idx > 0:
                return output_parts[exp_idx - 1]
        return None

    def _extract_simulation_setup(self) -> Optional[str]:
        """Extract simulation setup name from output path: .../simulation/<setup>/..."""
        output_parts = self.output_dir.parts
        if "simulation" in output_parts:
            simulation_idx = output_parts.index("simulation")
            if simulation_idx + 1 < len(output_parts):
                return output_parts[simulation_idx + 1]
        return None

    # ---- map rendering ----

    def _render_map(self, ego_x: float, ego_y: float) -> None:
        if self.map_api is None:
            return
        point = Point2D(ego_x, ego_y)
        radius = self.map_radius
        try:
            nearby = self.map_api.get_proximal_map_objects(
                point, radius, _MAP_QUERY_LAYERS)
        except Exception:
            return

        for layer in _MAP_QUERY_LAYERS:
            objs = nearby.get(layer, [])
            style = _MAP_POLYGON_STYLE.get(layer)
            if not objs or style is None:
                continue
            fc, ec, a, z, lw = style
            for mo in objs:
                try:
                    if hasattr(mo, 'polygon') and mo.polygon is not None:
                        coords = np.array(mo.polygon.exterior.coords)
                        self.ax_map.add_patch(MplPolygon(
                            coords, closed=True, facecolor=fc,
                            edgecolor=ec, linewidth=lw, alpha=a, zorder=z))
                except Exception:
                    pass

        for layer in (SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR):
            for mo in nearby.get(layer, []):
                try:
                    bl = getattr(mo, 'baseline_path', None)
                    if bl and hasattr(bl, 'discrete_path') and len(bl.discrete_path) > 1:
                        xs = [p.x for p in bl.discrete_path]
                        ys = [p.y for p in bl.discrete_path]
                        self.ax_map.plot(xs, ys, color='white', lw=0.8,
                                         ls='--', alpha=0.6, zorder=2)
                except Exception:
                    pass

        self.ax_map.set_xlim(ego_x - radius, ego_x + radius)
        self.ax_map.set_ylim(ego_y - radius, ego_y + radius)

    # ---- camera rendering ----

    @staticmethod
    def _show_cam(ax: plt.Axes, img_obj, label: str) -> None:
        """Display a single camera image (or placeholder) on *ax*."""
        ax.clear()
        ax.axis('off')
        if img_obj is not None:
            try:
                ax.imshow(img_obj.as_numpy)
            except Exception:
                ax.set_facecolor('#1a1a1a')
                ax.text(0.5, 0.5, 'Error', ha='center', va='center',
                        fontsize=9, color='#888', transform=ax.transAxes)
        else:
            ax.set_facecolor('#1a1a1a')
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    fontsize=9, color='#888', transform=ax.transAxes)
        ax.set_title(label, fontsize=8, pad=2)

    def _render_cameras(self, iteration_index: int) -> None:
        """Load all 8 camera images and display them."""
        images: Dict[CameraChannel, Any] = {}

        if self._cameras_available and self.scenario is not None:
            try:
                sensors = self.scenario.get_sensors_at_iteration(
                    iteration_index, _ALL_CAMERA_CHANNELS)
                if sensors is not None and sensors.images is not None:
                    images = sensors.images
            except Exception as exc:
                logger.debug(f"Camera load failed: {exc}")
                self._cameras_available = False

        # Row 0 – front arc
        for i, (ch, label) in enumerate(_CAMERA_ROW_0):
            self._show_cam(self.ax_cam_row0[i], images.get(ch), label)

        # Row 1 – rear arc
        for i, (ch, label) in enumerate(_CAMERA_ROW_1):
            self._show_cam(self.ax_cam_row1[i], images.get(ch), label)

    # ------------------------------------------------------------------
    # AbstractVisualization interface
    # ------------------------------------------------------------------

    def render_scenario(self, scenario: AbstractScenario, render_goal: bool) -> None:
        self.scenario = scenario
        self._cameras_available = True
        try:
            self.map_api = scenario.map_api
        except Exception:
            self.map_api = None

        self.ax_map.clear()
        self._legend_labels_added.clear()
        self._init_map_axes(scenario.scenario_name)

        if render_goal and hasattr(scenario, 'get_mission_goal'):
            try:
                goal = scenario.get_mission_goal()
                if goal:
                    self.ax_map.plot(goal.x, goal.y, marker='*', markersize=15,
                                    color='#27ae60', label='Goal', zorder=6)
            except Exception:
                pass

    def render_ego_state(self, state_center: EgoState) -> None:
        self.ego_state = state_center
        self._render_map(state_center.rear_axle.x, state_center.rear_axle.y)

        fp = state_center.car_footprint
        _draw_oriented_box(self.ax_map, fp.oriented_box,
                           color='#3498db', alpha=0.85, edgecolor='#2c3e50',
                           linewidth=1.2, label=self._unique_label('Ego Vehicle'))
        cx = fp.oriented_box.center.x
        cy = fp.oriented_box.center.y
        hd = fp.oriented_box.center.heading
        al = fp.oriented_box.half_length * 0.6
        self.ax_map.annotate(
            '', xy=(cx + np.cos(hd)*al, cy + np.sin(hd)*al),
            xytext=(cx, cy),
            arrowprops=dict(arrowstyle='->', color='white', lw=1.5), zorder=5)

    def render_polygon_trajectory(self, trajectory: List[StateSE2]) -> None:
        if trajectory:
            xs, ys = self._trajectory_map_xy(trajectory)
            self.ax_map.fill(xs, ys, alpha=0.3, color='cyan',
                             label=self._unique_label('Trajectory Polygon'))

    def render_trajectory(self, trajectory: List[StateSE2]) -> None:
        self.trajectory = trajectory
        if trajectory:
            xs, ys = self._trajectory_map_xy(trajectory)
            self.ax_map.plot(xs, ys, 'r--', lw=2,
                             label=self._unique_label('Planned Trajectory'),
                             alpha=0.7, zorder=5)
            self.ax_map.scatter(xs, ys, c='red', s=20, alpha=0.4, zorder=5)

    def render_observations(self, observations: Any) -> None:
        self.observations = observations
        if not isinstance(observations, DetectionsTracks):
            return
        for obj in observations.tracked_objects:
            ot = obj.tracked_object_type
            bx = obj.box
            cx, cy, h = bx.center.x, bx.center.y, bx.center.heading
            style = _OBJECT_TYPE_STYLE.get(
                ot, ('#95a5a6', getattr(ot, 'fullname', 'Other'), 8))
            color, tl, nv = style
            lbl = self._unique_label(tl)
            if ot == TrackedObjectType.VEHICLE:
                _draw_oriented_box(self.ax_map, bx, color=color, alpha=0.5, label=lbl)
            elif ot == TrackedObjectType.PEDESTRIAN:
                _draw_triangle(self.ax_map, cx, cy, h,
                               max(bx.length, bx.width, 1.2), color, label=lbl)
            elif ot == TrackedObjectType.TRAFFIC_CONE:
                _draw_triangle(self.ax_map, cx, cy, h,
                               max(bx.length, bx.width, 0.8), color,
                               inverted=True, alpha=0.7, label=lbl)
            else:
                _draw_regular_polygon(self.ax_map, cx, cy, h,
                                      max(bx.half_length, bx.half_width, 0.6),
                                      nv, color, label=lbl)

    def render(self, iteration: SimulationIteration) -> None:
        if iteration.index % self.save_every_n_steps != 0:
            return

        # --- cameras ---
        self._render_cameras(iteration.index)

        # --- legend ---
        handles, labels = self.ax_map.get_legend_handles_labels()
        if handles:
            by_label = dict(zip(labels, handles))
            self.ax_map.legend(by_label.values(), by_label.keys(),
                               loc='upper right', fontsize=7, framealpha=0.8)

        # --- info panel ---
        self.ax_info.clear()
        self.ax_info.axis('off')
        info = "Simulation Info\n\n"
        if self.planner_name:
            info += f"Planner:\n  {self.planner_name}\n\n"
        info += f"Time: {iteration.time_s:.2f} s\n"
        info += f"Index: {iteration.index}\n\n"
        if self.scenario:
            info += f"Scenario:\n  {self.scenario.scenario_name}\n"
            info += f"Type:\n  {self.scenario.scenario_type}\n\n"
        if self.ego_state:
            info += "Ego State:\n"
            info += f"  Pos: ({self.ego_state.rear_axle.x:.1f},\n"
            info += f"        {self.ego_state.rear_axle.y:.1f})\n"
            info += f"  Hdg: {np.degrees(self.ego_state.rear_axle.heading):.1f} deg\n"
            info += f"  Spd: {self.ego_state.dynamic_car_state.speed:.2f} m/s\n"
            info += f"  Acc: {self.ego_state.dynamic_car_state.acceleration:.2f} m/s2\n\n"
        if self.trajectory:
            info += f"Traj pts: {len(self.trajectory)}\n"
        self.ax_info.text(0.05, 0.95, info, va='top', fontsize=9,
                          family='monospace',
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                          transform=self.ax_info.transAxes)

        # --- save ---
        out = self.output_dir / f"frame_{iteration.index:06d}.png"
        self.fig.savefig(out, dpi=100, bbox_inches='tight')
        if self.show_plot:
            plt.pause(0.01)

        # --- clear for next frame ---
        self.ax_map.clear()
        self._legend_labels_added.clear()
        name = self.scenario.scenario_name if self.scenario else "Simulation"
        self._init_map_axes(name)

    def render_video_to_file(self) -> Optional[Path]:
        """
        Create an MP4 video from saved frame PNGs in output_dir.
        :return: Path to the output video, or None if no frames or disabled.
        """
        try:
            import cv2
        except ImportError:
            logger.warning("opencv-python required for video; install with: pip install opencv-python")
            return None
        if not self.render_video:
            return None
        frames = sorted(self.output_dir.glob("frame_*.png"))
        if not frames:
            logger.debug("No frames to create video from")
            return None
        # Build video filename with optional planner, launch timestamp, simulation setup,
        # scenario_type, log_name, scenario_name.
        launch_timestamp = self._extract_launch_timestamp()
        simulation_setup = self._extract_simulation_setup()
        if self.scenario is not None:
            name_tokens = [
                launch_timestamp,
                self.planner_name,
                simulation_setup,
                self.scenario.scenario_type,
                self.scenario.log_name,
                self.scenario.scenario_name,
                "simulation",
            ]
        else:
            name_tokens = [self.planner_name, launch_timestamp, simulation_setup, "simulation"]
        video_name = "--".join(
            self._safe_filename_token(token)
            for token in name_tokens
            if token
        ) + ".mp4"
        video_path = self.output_dir / video_name
        try:
            first = cv2.imread(str(frames[0]))
            if first is None:
                logger.warning("Could not read first frame for video")
                return None
            h, w = first.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, self.video_fps, (w, h))
            for fp in frames:
                img = cv2.imread(str(fp))
                if img is not None:
                    writer.write(img)
            writer.release()
            logger.info(f"Created video: {video_path} ({len(frames)} frames at {self.video_fps} FPS)")
            return video_path
        except Exception as exc:
            logger.warning(f"Failed to create video: {exc}")
            return None

    def close(self) -> None:
        plt.close(self.fig)
