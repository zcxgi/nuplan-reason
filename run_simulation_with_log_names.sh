#!/usr/bin/env bash
# Run simulation using log names from nuplan/log_names.json
# Usage: run from repo root, or set NUPLAN_DEVKIT_ROOT to the repo root.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Build scenario_filter.log_names from nuplan/log_names.json (Hydra list override format)
LOG_NAMES_OVERRIDE=$(python -c "
import json
with open('nuplan/log_names.json') as f:
    names = json.load(f)
# OmegaConf/Hydra list override: [item1,item2,...]
print('[' + ','.join(names) + ']')
")

python nuplan/planning/script/run_simulation.py \
  +simulation=closed_loop_nonreactive_agents \
  planner=idm_mobil_planner \
  scenario_builder=nuplan \
  scenario_filter=all_scenarios \
  scenario_filter.scenario_types="[changing_lane]" \
  "scenario_filter.log_names=$LOG_NAMES_OVERRIDE" \
  scenario_filter.num_scenarios_per_type=2 \
  +callback=[reasoning_demonstration_callback,visualization_callback] \
  worker=sequential
