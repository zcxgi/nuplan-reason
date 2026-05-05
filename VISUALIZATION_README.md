# 🎨 Demonstration Visualization - Quick Start

Visualize synthetic demonstrations with cameras, maps, agents, and trajectories.

## One Command Does Everything

```bash
python nuplan/planning/script/visualize_demonstrations.py \
    --file your_demo.json \
    --demo-index 0 \
    --with-map \
    --data-root dataset/nuplan-v1.1/splits/mini \
    --map-root dataset/maps
```

## What You Get

✅ **8 camera images** with automatic direction labels (Front, Left, Right, Back)  
✅ **Map visualization** showing road network (lanes, connectors)  
✅ **Ego vehicle** (blue) with position, heading arrow, and future trajectory  
✅ **Other agents** (red squares) showing other vehicles  
✅ **Timeframe alignment** - everything synchronized automatically  

## Documentation

| File | Purpose |
|------|---------|
| **📖 DEMONSTRATION_VISUALIZATION_GUIDE.md** | Complete guide (read this first) |
| **📋 SIMPLIFIED_STRUCTURE.md** | What changed and why |
| **✅ FINAL_SUMMARY.md** | Implementation summary |

## Quick Commands

```bash
# Summary statistics
python nuplan/planning/script/visualize_demonstrations.py --file demo.json --summary

# Cameras only (no map)
python nuplan/planning/script/visualize_demonstrations.py --file demo.json --demo-index 0

# Cameras + map + agents
python nuplan/planning/script/visualize_demonstrations.py \
    --file demo.json --demo-index 0 --with-map \
    --data-root dataset/nuplan-v1.1/splits/mini --map-root dataset/maps

# Batch PDF report
python nuplan/planning/script/visualize_demonstrations.py \
    --file demo.json --with-map \
    --data-root dataset/nuplan-v1.1/splits/mini --map-root dataset/maps \
    --max-demos 10 --output report.pdf

# Get help
python nuplan/planning/script/visualize_demonstrations.py --help
```

## Jupyter Tutorial

Interactive tutorial with examples: `tutorials/demonstration_visualization_tutorial.ipynb`

## Python API

```python
from pathlib import Path
from nuplan.planning.simulation.reasoning_demonstration import DemonstrationFile
from nuplan.planning.simulation.visualization.demonstration_map_visualization import (
    ScenarioFinder, visualize_demonstration_with_map
)

# Load and visualize
demo_file = DemonstrationFile.load_data(Path("demo.json"))
scenario_finder = ScenarioFinder(
    data_root="dataset/nuplan-v1.1/splits/mini",
    map_root="dataset/maps"
)

fig = visualize_demonstration_with_map(
    demo_file.demonstrations[0],
    scenario_finder
)

import matplotlib.pyplot as plt
plt.show()
```

## Requirements

**Basic:** Demonstration JSON file  
**Map:** nuPlan dataset (.db files) + map database  

## That's It!

Read **DEMONSTRATION_VISUALIZATION_GUIDE.md** for complete documentation.

---

**Built by:** Comprehensive exploration of nuPlan visualization code  
**Status:** ✅ Complete and tested  
**Features:** Camera labels, maps, agents, timeframe alignment, unified CLI
