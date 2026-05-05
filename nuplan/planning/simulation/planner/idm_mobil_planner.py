import sys
from pathlib import Path

# Ensure the vendored interplan package is importable
_interplan_root = Path(__file__).parents[4] / "third_party" / "interPlan"
if str(_interplan_root) not in sys.path:
    sys.path.insert(0, str(_interplan_root))

from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner  # noqa: E402, F401

__all__ = ["IDMMobilPlanner"]