# Modified from the Motional nuPlan devkit by the Neuro-Symbolic Drive contributors.
import pathlib
from typing import Optional, Union

from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback
from nuplan.planning.simulation.history.simulation_history import SimulationHistory, SimulationHistorySample
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.visualization.abstract_visualization import AbstractVisualization


class VisualizationCallback(AbstractCallback):
    """Callback to render simulation data as the simulation runs."""

    def __init__(
        self,
        renderer: AbstractVisualization,
        output_directory: Optional[Union[str, pathlib.Path]] = None,
        demonstration_dir: str = "reasoning_demonstrations",
    ):
        """
        Constructor for VisualizationCallback.
        :param renderer: handler to create visualization.
        :param output_directory: base output directory for experiment (when set, visualizations are saved
            under scenario-specific folder: output_directory/demonstration_dir/planner/type/log/scenario_name).
        :param demonstration_dir: subfolder name for scenario outputs (default: reasoning_demonstrations).
        """
        self._visualization = renderer
        self._output_directory = pathlib.Path(output_directory) if output_directory else None
        self._demonstration_dir = demonstration_dir

    def _get_scenario_folder(self, planner_name: str, scenario: AbstractScenario) -> pathlib.Path:
        """
        Compute scenario folder directory (same structure as ReasoningDemonstrationCallback).
        :param planner_name: planner name.
        :param scenario: for which to compute directory name.
        :return directory path.
        """
        return (
            self._output_directory
            / self._demonstration_dir
            / planner_name
            / scenario.scenario_type
            / scenario.log_name
            / scenario.scenario_name
        )

    def on_initialization_start(self, setup: SimulationSetup, planner: AbstractPlanner) -> None:
        """
        In initialization start just render scenario.
        When output_directory is set, updates renderer output_dir to scenario-specific folder.
        """
        if self._output_directory is not None:
            scenario_folder = self._get_scenario_folder(planner.name(), setup.scenario)
            visualization_folder = scenario_folder / "visualization"
            visualization_folder.mkdir(parents=True, exist_ok=True)
            self._visualization.output_dir = visualization_folder

        if hasattr(self._visualization, "planner_name"):
            self._visualization.planner_name = planner.name()

        self._visualization.render_scenario(setup.scenario, True)

    def on_initialization_end(self, setup: SimulationSetup, planner: AbstractPlanner) -> None:
        """Inherited, see superclass."""
        pass

    def on_step_start(self, setup: SimulationSetup, planner: AbstractPlanner) -> None:
        """Inherited, see superclass."""
        pass

    def on_step_end(self, setup: SimulationSetup, planner: AbstractPlanner, sample: SimulationHistorySample) -> None:
        """
        Render sample after a step
        """
        self._visualization.render_ego_state(sample.ego_state)
        self._visualization.render_observations(sample.observation)
        self._visualization.render_trajectory(sample.trajectory.get_sampled_trajectory())
        self._visualization.render(sample.iteration)

    def on_planner_start(self, setup: SimulationSetup, planner: AbstractPlanner) -> None:
        """Inherited, see superclass."""
        pass

    def on_planner_end(self, setup: SimulationSetup, planner: AbstractPlanner, trajectory: AbstractTrajectory) -> None:
        """Inherited, see superclass."""
        pass

    def on_simulation_start(self, setup: SimulationSetup) -> None:
        """Inherited, see superclass."""
        pass

    def on_simulation_end(self, setup: SimulationSetup, planner: AbstractPlanner, history: SimulationHistory) -> None:
        """
        Render the last frame and create video from all saved frames.
        """
        self.on_step_end(setup, planner, history.data[-1])
        if hasattr(self._visualization, "render_video_to_file"):
            self._visualization.render_video_to_file()
