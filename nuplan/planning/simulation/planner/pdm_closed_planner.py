import sys
from pathlib import Path

# Ensure the vendored tuplan_garage package is importable (root is third_party/tuplan_garage)
_tuplan_garage_root = Path(__file__).parents[4] / "third_party" / "tuplan_garage"
if str(_tuplan_garage_root) not in sys.path:
    sys.path.insert(0, str(_tuplan_garage_root))

from tuplan_garage.planning.simulation.planner.pdm_planner.pdm_closed_planner import (  # noqa: E402, F401
    PDMClosedPlanner,
)

__all__ = ["PDMClosedPlanner"]
