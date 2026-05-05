#!/bin/bash
# Production script for DETAILED (CoT) reasoning data generation.
# Same pipeline as run_reasoning_production.sh but uses detailed reasoning mode.
# Supports CPU-parallel execution for faster generation.
#
# Usage:
#   conda activate nuplan
#   cd third_party/nuplan-devkit
#   bash nuplan/run_reasoning_detailed_production.sh [MAX_PER_TYPE] [BATCH_SIZE] [NUM_WORKERS]
#
# Arguments:
#   MAX_PER_TYPE  - max scenarios per type per batch (default: 2)
#   BATCH_SIZE    - number of DB files per batch (default: 10)
#   NUM_WORKERS   - parallel CPU workers, 1=sequential (default: 16)

set -euo pipefail
export PYTHONUNBUFFERED=1

# Data paths — override via env vars or adjust the defaults below
export NUPLAN_DATA_ROOT="${NUPLAN_DATA_ROOT:-$HOME/nuplan/dataset/nuplan-v1.1/full_dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$HOME/nuplan/dataset/maps}"
export NUPLAN_EXP_ROOT="${NUPLAN_EXP_ROOT:-$HOME/nuplan/exp/reasoning_detailed_production}"

MAX_PER_TYPE="${1:-2}"
BATCH_SIZE="${2:-10}"
NUM_WORKERS="${3:-16}"

# Worker config: 1 = sequential (safe, slow), >1 = parallel (fast)
if [ "${NUM_WORKERS}" -le 1 ]; then
    WORKER_CFG="worker=sequential"
    WORKER_DESC="sequential"
else
    WORKER_CFG="worker=single_machine_thread_pool worker.use_process_pool=true worker.max_workers=${NUM_WORKERS}"
    WORKER_DESC="${NUM_WORKERS} parallel workers"
fi

echo "=============================================="
echo "[Detailed] Reasoning Data Generation (CoT)"
echo "=============================================="
echo "[Detailed] Data root:     ${NUPLAN_DATA_ROOT}"
echo "[Detailed] Maps root:     ${NUPLAN_MAPS_ROOT}"
echo "[Detailed] Exp root:      ${NUPLAN_EXP_ROOT}"
echo "[Detailed] Max per type:  ${MAX_PER_TYPE}"
echo "[Detailed] Batch size:    ${BATCH_SIZE} DBs per batch"
echo "[Detailed] Worker:        ${WORKER_DESC}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

# Step 1: Discover logs with sensor data
DB_LIST_FILE="/tmp/nuplan_sensor_db_list.txt"
echo "[Detailed] Discovering logs with sensor data..."
python -c "
import os, glob, sys
base = os.path.join('${NUPLAN_DATA_ROOT}', 'nuplan-v1.1')
sensor_dir = os.path.join(base, 'sensor_blobs')
if not os.path.isdir(sensor_dir):
    print('ERROR: sensor_blobs directory not found', file=sys.stderr)
    sys.exit(1)
sensor_logs = set(os.listdir(sensor_dir))
db_files = []
for split_dir in sorted(glob.glob(os.path.join(base, 'train_*'))):
    if not os.path.isdir(split_dir):
        continue
    for db_file in sorted(glob.glob(os.path.join(split_dir, '*.db'))):
        name = os.path.splitext(os.path.basename(db_file))[0]
        if name in sensor_logs:
            db_files.append(db_file)
with open('${DB_LIST_FILE}', 'w') as f:
    for p in db_files:
        f.write(p + '\n')
print(f'Found {len(db_files)} logs with sensor data')
"

TOTAL_DBS=$(wc -l < "${DB_LIST_FILE}")
if [ "${TOTAL_DBS}" -eq 0 ]; then
    echo "[Detailed] ERROR: No logs with sensor data found!"
    exit 1
fi

TOTAL_BATCHES=$(( (TOTAL_DBS + BATCH_SIZE - 1) / BATCH_SIZE ))
echo "[Detailed] Total DBs: ${TOTAL_DBS}, Batches: ${TOTAL_BATCHES}"

# Step 2: Process in batches
BATCH_NUM=0
OFFSET=0
while [ ${OFFSET} -lt ${TOTAL_DBS} ]; do
    BATCH_NUM=$((BATCH_NUM + 1))

    BATCH_DBS=$(sed -n "$((OFFSET+1)),$((OFFSET+BATCH_SIZE))p" "${DB_LIST_FILE}" | tr '\n' ',' | sed 's/,$//')
    BATCH_COUNT=$(echo "${BATCH_DBS}" | tr ',' '\n' | wc -l)

    echo ""
    echo "=============================================="
    echo "[Detailed] Batch ${BATCH_NUM}/${TOTAL_BATCHES} (${BATCH_COUNT} DBs, offset ${OFFSET})"
    echo "=============================================="

    python -u -m nuplan.planning.script.run_simulation \
        +simulation=open_loop_boxes \
        planner=reasoning_idm_planner \
        scenario_builder=nuplan \
        "scenario_builder.db_files=[${BATCH_DBS}]" \
        scenario_builder.include_cameras=true \
        scenario_filter=all_scenarios \
        "scenario_filter.num_scenarios_per_type=${MAX_PER_TYPE}" \
        +callback=[reasoning_demonstration_callback_detailed] \
        ${WORKER_CFG} \
        run_metric=false \
    || echo "[Detailed] WARNING: Batch ${BATCH_NUM} had errors (data may still be saved)"

    OFFSET=$((OFFSET + BATCH_SIZE))
done

echo ""
echo "=============================================="
echo "[Detailed] All ${TOTAL_BATCHES} batches complete!"
echo "=============================================="
echo "[Detailed] Output in: ${NUPLAN_EXP_ROOT}"
echo ""
echo "[Detailed] Next steps:"
echo "  1. Merge data:"
echo "     cd Impromptu-VLA"
echo "     python scripts/merge_reasoning_data.py \\"
echo "         --input_dir ${NUPLAN_EXP_ROOT} \\"
echo "         --output_dir data/impromptu/jsons/train \\"
echo "         --suffix detailed"
echo ""
echo "  2. Train with detailed reasoning data:"
echo "     Edit your training YAML to set:"
echo "       dataset: QA_train_impromptu,QA_train_reasoning_detailed_3cam"
