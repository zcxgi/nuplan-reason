"""
Enhanced demonstration visualization with map and agent trajectories.

This module extends the basic demonstration visualization by adding:
- Map visualization from scenario
- Agent trajectory visualization
- Combined view of camera images with map context
"""

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec

from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.nuplan_map.map_factory import NuPlanMapFactory, get_maps_db
from nuplan.database.nuplan_db.nuplan_db_utils import get_lidarpc_sensor_data
from nuplan.database.nuplan_db.nuplan_scenario_queries import (
    get_sensor_data_token_timestamp_from_db,
    get_sensor_token_map_name_from_db,
)
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_filter_utils import discover_log_dbs
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import (
    DEFAULT_SCENARIO_NAME,
    ScenarioExtractionInfo,
)
from nuplan.planning.simulation.reasoning_demonstration import DemonstrationFile, ReasoningDemonstration
from nuplan.planning.simulation.visualization.demonstration_visualization import (
    decode_base64_image,
    visualize_demonstration_grid,
)

logger = logging.getLogger(__name__)


def extract_camera_direction(image_path: str) -> str:
    """
    Extract camera direction from image path.
    
    Camera naming convention:
    - CAM_F0: Front camera
    - CAM_L0, CAM_L1: Left cameras
    - CAM_R0, CAM_R1: Right cameras
    - CAM_B0: Back camera
    
    :param image_path: Path to image containing camera code.
    :return: Human-readable camera direction (e.g., "Front (F0)").
    
    Example:
        >>> extract_camera_direction("/path/to/CAM_F0/image.jpg")
        "Front (F0)"
    """
    # Extract CAM_XX from path
    match = re.search(r'CAM_([FLRB]\d+)', str(image_path))
    if match:
        cam_code = match.group(1)
        # Map to readable names
        direction_map = {
            'F': 'Front',
            'L': 'Left',
            'R': 'Right',
            'B': 'Back'
        }
        direction = direction_map.get(cam_code[0], 'Unknown')
        return f"{direction} ({cam_code})"
    return "Camera"


class ScenarioFinder:
    """Helper class to find scenarios from demonstration IDs."""
    
    def __init__(
        self,
        data_root: str,
        map_root: str,
        map_version: str = "nuplan-maps-v1.0",
        sensor_root: Optional[str] = None,
    ):
        """
        Initialize scenario finder.
        
        :param data_root: Root directory for nuPlan data (contains .db files).
        :param map_root: Root directory for maps.
        :param map_version: Map version to use.
        :param sensor_root: Optional sensor root directory.
        """
        self.data_root = Path(data_root)
        self.map_root = Path(map_root)
        self.map_version = map_version
        self.sensor_root = Path(sensor_root) if sensor_root else None
        
        # Discover all .db files
        logger.info(f"Discovering .db files in {data_root}")
        self.db_files = discover_log_dbs(str(self.data_root))
        logger.info(f"Found {len(self.db_files)} .db files")
        
        # Create token to db file mapping
        self._token_to_db_cache: Dict[str, str] = {}
    
    def find_db_file_for_token(self, token: str) -> Optional[str]:
        """
        Find the .db file containing the given lidar token.
        
        :param token: Lidar PC token (scenario name).
        :return: Path to .db file or None if not found.
        """
        # Check cache first
        if token in self._token_to_db_cache:
            return self._token_to_db_cache[token]
        
        # Search through all db files by trying to get timestamp for token
        for db_file in self.db_files:
            try:
                # Try to get timestamp - if it succeeds, token exists in this db
                get_sensor_data_token_timestamp_from_db(
                    db_file, get_lidarpc_sensor_data(), token
                )
                # If we got here, token exists in this db
                self._token_to_db_cache[token] = db_file
                logger.info(f"Found token {token} in {db_file}")
                return db_file
            except Exception:
                # Token not in this db, continue searching
                continue
        
        logger.warning(f"Token {token} not found in any .db file")
        return None
    
    def load_scenario_from_demonstration(
        self,
        demonstration: ReasoningDemonstration,
        scenario_duration: float = 15.0,
    ) -> Optional[NuPlanScenario]:
        """
        Load scenario from a demonstration.
        
        :param demonstration: Reasoning demonstration.
        :param scenario_duration: Duration of scenario in seconds.
        :return: NuPlanScenario or None if not found.
        """
        # Extract scenario token from demonstration ID
        # Format: "scenario_token_index" e.g., "3ff4765be3165a70_0"
        scenario_token = demonstration.id.split('_')[0]
        
        # Find db file
        db_file = self.find_db_file_for_token(scenario_token)
        if not db_file:
            return None
        
        try:
            # Get timestamp and map name
            timestamp = get_sensor_data_token_timestamp_from_db(
                db_file, get_lidarpc_sensor_data(), scenario_token
            )
            map_name = get_sensor_token_map_name_from_db(
                db_file, get_lidarpc_sensor_data(), scenario_token
            )
            
            # Create scenario
            scenario = NuPlanScenario(
                data_root=str(self.data_root),
                log_file_load_path=db_file,
                initial_lidar_token=scenario_token,
                initial_lidar_timestamp=timestamp,
                scenario_type=DEFAULT_SCENARIO_NAME,
                map_root=str(self.map_root),
                map_version=self.map_version,
                map_name=map_name,
                scenario_extraction_info=ScenarioExtractionInfo(
                    DEFAULT_SCENARIO_NAME,
                    scenario_duration,
                    -2.0,  # Start 2s before
                    0.5,   # 0.5 subsample ratio
                ),
                ego_vehicle_parameters=get_pacifica_parameters(),
                sensor_root=str(self.sensor_root) if self.sensor_root else None,
            )
            
            return scenario
            
        except Exception as e:
            logger.error(f"Error loading scenario for {scenario_token}: {e}")
            return None


def render_map_with_trajectories(
    scenario: NuPlanScenario,
    ax: plt.Axes,
    radius: float = 80.0,
    show_agents: bool = True,
    show_ego_trajectory: bool = True,
    trajectory_length: int = 20,
    timeframe_index: int = 0,
) -> None:
    """
    Render map with ego and agent trajectories on a matplotlib axes.
    
    :param scenario: NuPlan scenario.
    :param ax: Matplotlib axes to draw on.
    :param radius: Radius around ego to visualize (meters).
    :param show_agents: Whether to show agents.
    :param show_ego_trajectory: Whether to show ego trajectory.
    :param trajectory_length: Number of future steps to show.
    :param timeframe_index: Iteration index within the scenario to visualize.
    """
    # Get ego state at the specified timeframe
    ego_state = scenario.get_ego_state_at_iteration(timeframe_index)
    ego_x = ego_state.rear_axle.x
    ego_y = ego_state.rear_axle.y
    ego_heading = ego_state.rear_axle.heading
    
    # Get map API
    map_api = scenario.map_api
    
    # Set axis limits
    ax.set_xlim(ego_x - radius, ego_x + radius)
    ax.set_ylim(ego_y - radius, ego_y + radius)
    ax.set_aspect('equal')
    ax.set_title(f"Map View: {scenario.scenario_name}")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    
    # Render map layers
    try:
        # Get nearby map elements
        from nuplan.common.actor_state.state_representation import Point2D
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer
        
        # Query nearby lanes
        point = Point2D(ego_x, ego_y)
        nearby_lanes = map_api.get_proximal_map_objects(
            point, radius, [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
        )
        
        # Draw lanes
        for layer_name, map_objs in nearby_lanes.items():
            for map_obj in map_objs:
                try:
                    if hasattr(map_obj, 'polygon'):
                        # Draw as polygon
                        polygon = map_obj.polygon
                        if polygon:
                            coords = np.array(polygon.exterior.coords)
                            ax.fill(coords[:, 0], coords[:, 1], 
                                   color='gray', alpha=0.3, edgecolor='white', linewidth=0.5)
                    elif hasattr(map_obj, 'baseline_path'):
                        # Draw as line
                        baseline = map_obj.baseline_path()
                        if baseline and hasattr(baseline, 'discrete_path'):
                            # Handle both Point objects and tuples
                            discrete_path = baseline.discrete_path
                            if len(discrete_path) > 0:
                                if hasattr(discrete_path[0], 'x'):
                                    coords = np.array([(p.x, p.y) for p in discrete_path])
                                else:
                                    coords = np.array(discrete_path)
                                ax.plot(coords[:, 0], coords[:, 1], 
                                       color='white', linewidth=1.0, alpha=0.7)
                except Exception as obj_e:
                    # Skip this object if it fails
                    pass
    except Exception as e:
        logger.warning(f"Error rendering map: {e}")
    
    # Draw ego trajectory (from current timeframe forward)
    if show_ego_trajectory:
        try:
            # Get future trajectory starting from timeframe_index
            ego_states = []
            max_iterations = scenario.get_number_of_iterations()
            for i in range(timeframe_index, min(timeframe_index + trajectory_length, max_iterations)):
                state = scenario.get_ego_state_at_iteration(i)
                # Handle both object attributes and tuple/dict access
                if hasattr(state, 'rear_axle'):
                    ego_states.append((state.rear_axle.x, state.rear_axle.y))
                elif hasattr(state, 'center'):
                    ego_states.append((state.center.x, state.center.y))
            
            if ego_states:
                ego_traj = np.array(ego_states)
                ax.plot(ego_traj[:, 0], ego_traj[:, 1], 
                       'b-', linewidth=2.0, label='Ego Trajectory')
                ax.scatter(ego_traj[0, 0], ego_traj[0, 1], 
                          c='blue', s=100, marker='o', label='Ego Current', zorder=10)
        except Exception as e:
            logger.warning(f"Error rendering ego trajectory: {e}")
    
    # Draw agents at the specified timeframe
    if show_agents:
        try:
            # Get agents at the specified timeframe
            tracked_objects = scenario.get_tracked_objects_at_iteration(timeframe_index)
            
            for obj in tracked_objects.tracked_objects:
                # Draw agent box
                center_x = obj.center.x
                center_y = obj.center.y
                
                # Simple circle representation for agents
                ax.scatter(center_x, center_y, c='red', s=50, alpha=0.6, marker='s')
        except Exception as e:
            logger.warning(f"Error rendering agents: {e}")
    
    # Draw ego vehicle
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Affine2D
    
    vehicle_length = 4.5
    vehicle_width = 2.0
    
    # Create rectangle centered at origin
    rect = Rectangle(
        (-vehicle_width/2, -vehicle_length/2),
        vehicle_width,
        vehicle_length,
        linewidth=2,
        edgecolor='blue',
        facecolor='cyan',
        alpha=0.8,
        label='Ego Vehicle'
    )
    
    # Transform to ego position and heading
    t = Affine2D().rotate(ego_heading).translate(ego_x, ego_y) + ax.transData
    rect.set_transform(t)
    ax.add_patch(rect)
    
    # Draw heading arrow
    arrow_length = 5.0
    arrow_dx = arrow_length * np.cos(ego_heading)
    arrow_dy = arrow_length * np.sin(ego_heading)
    ax.arrow(ego_x, ego_y, arrow_dx, arrow_dy,
            head_width=1.5, head_length=1.5, fc='blue', ec='blue', alpha=0.7)
    
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)


def visualize_demonstration_with_map(
    demonstration: ReasoningDemonstration,
    scenario_finder: ScenarioFinder,
    max_images: int = 8,
    figsize: Tuple[int, int] = (20, 12),
    map_radius: float = 80.0,
) -> Optional[plt.Figure]:
    """
    Visualize demonstration with camera images and map view.
    
    :param demonstration: Reasoning demonstration.
    :param scenario_finder: ScenarioFinder instance.
    :param max_images: Maximum number of camera images to show.
    :param figsize: Figure size.
    :param map_radius: Radius for map visualization.
    :return: Matplotlib figure or None if scenario not found.
    """
    # Load scenario
    scenario = scenario_finder.load_scenario_from_demonstration(demonstration)
    if scenario is None:
        logger.warning(f"Could not load scenario for demonstration {demonstration.id}")
        return None
    
    # Get timeframe index for this demonstration
    timeframe_index = demonstration.get_timeframe_index()
    
    # Decode images
    images = [decode_base64_image(img_str) for img_str in demonstration.images[:max_images]]
    num_images = len(images)
    
    # Create figure with gridspec
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)
    
    # Title
    fig.suptitle(
        f"Demonstration with Map: {demonstration.id}\n"
        f"Scenario: {scenario.scenario_name} | Timeframe: {timeframe_index}",
        fontsize=14,
        fontweight='bold'
    )
    
    # Plot camera images (top two rows) with camera direction labels
    for idx, img in enumerate(images):
        if idx < 4:
            ax = fig.add_subplot(gs[0, idx])
        elif idx < 8:
            ax = fig.add_subplot(gs[1, idx - 4])
        else:
            break
        
        ax.imshow(np.array(img))
        
        # Extract and show camera direction from image path
        camera_dir = extract_camera_direction(demonstration.images[idx])
        ax.set_title(f"{camera_dir}", fontsize=10, fontweight='bold', color='darkblue')
        ax.axis('off')
    
    # Plot map with trajectories (bottom row, span all columns)
    # Use the correct timeframe from the demonstration
    ax_map = fig.add_subplot(gs[2, :])
    render_map_with_trajectories(
        scenario,
        ax_map,
        radius=map_radius,
        show_agents=True,
        show_ego_trajectory=True,
        timeframe_index=timeframe_index,
    )
    
    return fig


def visualize_demonstration_file_with_maps(
    demonstration_file: Union[DemonstrationFile, str, Path],
    scenario_finder: ScenarioFinder,
    max_demonstrations: Optional[int] = None,
    images_per_demo: int = 8,
    output_pdf: Optional[Path] = None,
    map_radius: float = 80.0,
) -> List[plt.Figure]:
    """
    Visualize demonstration file with maps for each demonstration.
    
    :param demonstration_file: DemonstrationFile or path to file.
    :param scenario_finder: ScenarioFinder instance.
    :param max_demonstrations: Maximum number of demonstrations to visualize.
    :param images_per_demo: Maximum images per demonstration.
    :param output_pdf: Optional path to save as PDF.
    :param map_radius: Radius for map visualization.
    :return: List of matplotlib figures.
    """
    # Load file if path provided
    if isinstance(demonstration_file, (str, Path)):
        demonstration_file = DemonstrationFile.load_data(Path(demonstration_file))
    
    demonstrations = demonstration_file.demonstrations
    if max_demonstrations:
        demonstrations = demonstrations[:max_demonstrations]
    
    figures = []
    
    for i, demo in enumerate(demonstrations):
        logger.info(f"Visualizing demonstration {i+1}/{len(demonstrations)}: {demo.id}")
        
        fig = visualize_demonstration_with_map(
            demo,
            scenario_finder,
            max_images=images_per_demo,
            figsize=(20, 12),
            map_radius=map_radius,
        )
        
        if fig:
            figures.append(fig)
        else:
            logger.warning(f"Skipping demonstration {demo.id} (scenario not found)")
    
    # Save to PDF if requested
    if output_pdf and figures:
        output_pdf = Path(output_pdf)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        
        with PdfPages(output_pdf) as pdf:
            for fig in figures:
                pdf.savefig(fig, bbox_inches='tight')
        
        logger.info(f"Saved {len(figures)} demonstrations to {output_pdf}")
    
    return figures


def create_side_by_side_visualization(
    demonstration: ReasoningDemonstration,
    scenario_finder: ScenarioFinder,
    frame_index: int = 0,
    figsize: Tuple[int, int] = (16, 6),
) -> Optional[plt.Figure]:
    """
    Create side-by-side visualization of camera image and map view.
    
    :param demonstration: Reasoning demonstration.
    :param scenario_finder: ScenarioFinder instance.
    :param frame_index: Index of frame to visualize.
    :param figsize: Figure size.
    :return: Matplotlib figure or None.
    """
    # Load scenario
    scenario = scenario_finder.load_scenario_from_demonstration(demonstration)
    if scenario is None:
        return None
    
    # Get timeframe index for this demonstration
    timeframe_index = demonstration.get_timeframe_index()
    
    # Decode image
    if frame_index >= len(demonstration.images):
        frame_index = 0
    
    img = decode_base64_image(demonstration.images[frame_index])
    
    # Create figure
    fig, (ax_img, ax_map) = plt.subplots(1, 2, figsize=figsize)
    
    # Plot image with camera direction
    ax_img.imshow(np.array(img))
    camera_dir = extract_camera_direction(demonstration.images[frame_index])
    ax_img.set_title(f"{camera_dir}", fontsize=12, fontweight='bold', color='darkblue')
    ax_img.axis('off')
    
    # Plot map at the correct timeframe
    render_map_with_trajectories(
        scenario,
        ax_map,
        radius=80.0,
        show_agents=True,
        show_ego_trajectory=True,
        timeframe_index=timeframe_index,
    )
    
    fig.suptitle(
        f"Demonstration: {demonstration.id} | Timeframe: {timeframe_index}",
        fontsize=13,
        fontweight='bold'
    )
    
    plt.tight_layout()
    return fig
