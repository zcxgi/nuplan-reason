# NuPlan-Reasoning — Consolidated Codebase & Benchmark Summary

> Synthesized from three prior benchmark documents and a full codebase audit.
> Covers project purpose, architecture, planners, benchmarks, metrics, scoring, data generation, and operational guidance.

---

## Table of Contents

- [1. What This Repository Is](#1-what-this-repository-is)
- [2. Three-Layer Architecture](#2-three-layer-architecture)
- [3. Reasoning Data Generation — The Core Contribution](#3-reasoning-data-generation--the-core-contribution)
- [4. Planners](#4-planners)
- [5. Simulation Framework](#5-simulation-framework)
- [6. Benchmarks — Which to Run and When](#6-benchmarks--which-to-run-and-when)
- [7. All Metrics — Semantics and Score Ranges](#7-all-metrics--semantics-and-score-ranges)
- [8. Score Computation — Full Algebra](#8-score-computation--full-algebra)
- [9. Data Flow — Simulation to Final Score](#9-data-flow--simulation-to-final-score)
- [10. Entry Points and Shell Scripts](#10-entry-points-and-shell-scripts)
- [11. Training Infrastructure](#11-training-infrastructure)
- [12. Pitfalls and Operational Notes](#12-pitfalls-and-operational-notes)
- [13. File Index](#13-file-index)

---

## 1. What This Repository Is

**NuPlan-Reasoning** is a research framework that generates structured **Chain-of-Thought (CoT) supervision data** for autonomous driving planners. It sits on top of three open-source projects:

| Foundation | Role |
|------------|------|
| [nuplan-devkit](https://github.com/motional/nuplan-devkit) | Simulation engine, metric definitions, aggregation, dataset/map APIs |
| [tuplan_garage](https://github.com/autonomousvision/tuplan_garage) | PDM planner family (Closed/Open/Hybrid), GC-PGP, Val14 benchmark split |
| [interPlan](https://github.com/mh0797/interPlan) | Interactive scenario augmentation, modified IDM agents, lane-change and obstacle-sorting metrics |

The **unique contribution** of this repo is a pipeline that **instruments heuristic planner execution**, extracts per-step rationales (IDM gap/acceleration logic, PDM proposal scoring internals, MOBIL lane-change reasoning), pairs them with multi-camera images and ego history, and serializes them as **structured QA pairs** (`<REASONING>` + `<PLANNING>` tags) suitable for training vision-language-action (VLA) models.

**Status:** Work in progress. The reasoning pipeline is functional; the benchmark evaluation stack is inherited upstream and fully operational.

---

## 2. Three-Layer Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│  LAYER 3: NuPlan-Reasoning (this repo's contributions)               │
│  ─ Reasoning planners (ReasoningIDMPlanner, ReasoningPDMClosedPlanner)│
│  ─ ReasoningDemonstrationCallback (CoT data serialization)           │
│  ─ PlanningReasoning / reasoning_trace (text generation)             │
│  ─ Shell scripts for production data generation                      │
├────────────────────────────────────────────────────────────────────────┤
│  LAYER 2: Third-party extensions                                     │
│  ─ tuplan_garage: PDM planners, GC-PGP model, Val14 split, PDMScorer│
│  ─ interPlan: Modified scenarios, IDM-modified agents, MOBIL planner,│
│    lane_changes_to_goal, ego_sorts_obstacle, custom aggregator       │
├────────────────────────────────────────────────────────────────────────┤
│  LAYER 1: nuplan-devkit (core)                                       │
│  ─ Simulation loop, ego controllers, observations, time control      │
│  ─ MetricsEngine, all standard metric implementations                │
│  ─ WeightedAverageMetricAggregator, leaderboard writer               │
│  ─ Training framework (LightningModule, feature builders, models)    │
│  ─ Scenario builder, map API, database loaders                       │
│  ─ NuBoard visualization                                             │
└────────────────────────────────────────────────────────────────────────┘
```

### Key directories

| Path | Contents |
|------|----------|
| `nuplan/planning/simulation/` | Simulation loop, controllers, observations, callbacks, planners |
| `nuplan/planning/metrics/` | All metric implementations, engine, aggregators |
| `nuplan/planning/training/` | PyTorch Lightning training, feature builders, models |
| `nuplan/planning/script/` | Hydra entry points (`run_simulation.py`, `run_training.py`, etc.) and configs |
| `nuplan/common/` | Actor state, geometry, map abstractions |
| `nuplan/database/` | nuPlan DB loaders and ORM |
| `third_party/tuplan_garage/tuplan_garage/planning/simulation/planner/pdm_planner/` | PDM planner hierarchy |
| `third_party/tuplan_garage/tuplan_garage/planning/training/` | GC-PGP and PDM model training |
| `third_party/interPlan/interplan/planning/` | Scenario modifications, IDM agents, interPlan metrics |

---

## 3. Reasoning Data Generation — The Core Contribution

### 3.1 Architecture

The reasoning pipeline does **not change** the planning algorithms. It wraps heuristic planners to **observe and narrate** their internal decisions:

```
Heuristic Planner (IDM / PDM-Closed / MOBIL)
    │
    ├── Normal trajectory computation (unchanged)
    │
    └── Side-channel: populate _last_reasoning or _step_reasoning
            │
            ▼
ReasoningDemonstrationCallback.on_planner_end()
    │
    ├── Resolve 8-cam / 3-cam image paths from lidar tokens
    ├── Build ego history text (2s, 0.5s steps, ego-relative coords)
    ├── Optionally include mission goal in ego-relative form
    ├── Read planner reasoning (PlanningReasoning or raw strings)
    └── Accumulate per-step ReasoningDemonstration
            │
            ▼
on_simulation_end() → write {scenario}_8cam.json, {scenario}_3cam.json
```

### 3.2 Output format

Each JSON file is a list of `ReasoningDemonstration` records:

```json
{
  "id": "<scenario_name>_step_<N>",
  "images": ["/path/to/cam0.jpg", ...],
  "messages": [
    {
      "role": "user",
      "content": "Given 8 camera images... ego history... predict 10 waypoints over 5s..."
    },
    {
      "role": "assistant",
      "content": "<REASONING>[Scene Classification]...[IDM/PDM reasoning]...</REASONING>\n<PLANNING>[[x1,y1],[x2,y2],...]</PLANNING>"
    }
  ]
}
```

### 3.3 Reasoning modes

| Mode | Callback config | Text style |
|------|-----------------|------------|
| **Concise** | `reasoning_demonstration_callback.yaml` | Summary-level reasoning from `PlanningReasoning.to_concise_text()` |
| **Detailed** | `reasoning_demonstration_callback_detailed.yaml` | Step-by-step CoT narrative from `PlanningReasoning.to_detailed_text()` |

### 3.4 Reasoning planners

| Planner | Base class | What it captures |
|---------|-----------|------------------|
| `ReasoningIDMPlanner` | `IDMPlanner` | Leading object type, IDM gap/desired gap, clamped acceleration, red light states |
| `ReasoningPDMClosedPlanner` | `AbstractPDMClosedPlanner` (tuplan_garage) | Scene description, all proposal scores (multi/weighted metrics), safety evaluation, proposal selection rationale, emergency brake triggers |
| `IDMMobilPlanner` (interPlan) | `AbstractIDMPlanner` | Lane-change incentives, politeness factor, MOBIL thresholds, push decisions |

### 3.5 Downstream use

The `messages` + `images` schema is designed for **supervised finetuning of VLA models** — the user message is a multi-modal prompt (cameras + text history), and the assistant response is a rationale + structured waypoint plan. This enables training models that can both **explain** their decisions and **output trajectories**.

---

## 4. Planners

### 4.1 Planner taxonomy

```
AbstractPlanner (nuplan)
├── IDMPlanner (nuplan) ← rule-based, Intelligent Driver Model
│   ├── ReasoningIDMPlanner (this repo) ← instrumented for CoT
│   └── AbstractIDMPlanner → IDMMobilPlanner (interPlan) ← MOBIL lane changes
├── MLPlanner (nuplan) ← wraps any TorchModuleWrapper
│   ├── + UrbanDriverOpenLoopModel ← attention-based open-loop
│   ├── + RasterModel (PlanCNN) ← CNN on rasterized input
│   └── + PGPModel (GC-PGP, tuplan_garage) ← graph-based multimodal
├── SimplePlanner (nuplan) ← constant-velocity baseline
├── LogFuturePlanner (nuplan) ← log replay
├── AbstractPDMPlanner (tuplan_garage)
│   ├── PDMOpenPlanner ← learned open-loop on centerline prior
│   └── AbstractPDMClosedPlanner
│       ├── PDMClosedPlanner ← IDM proposals + simulation + scoring
│       ├── PDMHybridPlanner ← closed-loop + learned residual
│       └── ReasoningPDMClosedPlanner (this repo) ← instrumented for CoT
└── RemotePlanner, SubmissionPlanner (infra)
```

### 4.2 PDM family details

The PDM planners share a common route/map infrastructure (Dijkstra centerline, drivable area polygons) and differ in trajectory generation:

| Planner | Trajectory source | Training required |
|---------|------------------|-------------------|
| **PDM-Closed** | IDM-policy proposal generation → kinematic bicycle simulation → PDMScorer selects best | No |
| **PDM-Open** | MLP on ego history + centerline → future SE(2) states | Yes (PDMOpenModel) |
| **PDM-Hybrid** | PDM-Closed for initial horizon, then PDM-Offset model residual for the tail | Yes (PDMOffsetModel) |

**PDMScorer** (planner-internal, not the benchmark scorer) mirrors nuPlan metrics:

| Metric type | Metrics | Aggregation |
|-------------|---------|-------------|
| Multiplicative | No-collision, drivable-area, driving-direction | Product |
| Weighted | Progress (w=5), TTC (w=5), comfort (w=2) | Weighted average |

Final proposal score = product(multiplicative) × weighted_average(weighted). Best proposal is argmax; if unsafe, emergency brake engages.

### 4.3 GC-PGP

Graph-based encoder (GRU + GAT on lane graph + agent trajectories) → policy over graph edges → traversal sampling → latent variable decoder → multimodal trajectory output. Two-phase training: pretrain aggregator on GT traversals, then end-to-end.

---

## 5. Simulation Framework

### 5.1 Core loop

```
SimulationRunner
  └── Simulation
        ├── SimulationSetup (scenario, controller, observation, time_controller)
        ├── SimulationHistoryBuffer (rolling window for planner input)
        ├── SimulationHistory (full recording)
        └── Callbacks (metric, serialization, visualization, reasoning)

Per timestep:
  1. observation.get_observation() → DetectionsTracks
  2. planner.compute_planner_trajectory(PlannerInput) → AbstractTrajectory
  3. ego_controller.track_trajectory(trajectory)
  4. time_controller.advance()
  5. callbacks.on_step_end()
```

### 5.2 Ego controllers

| Controller | Behavior |
|------------|----------|
| `PerfectTracking` | Ego follows planned trajectory exactly |
| `TwoStageController` | LQR tracker on kinematic bicycle model |
| `LogPlaybackController` | Ego replays log states (open-loop) |

### 5.3 Observations

| Observation | Used by |
|-------------|---------|
| `TracksObservation` | Standard closed-loop (log replay agents) |
| `IDMAgentsObservation` | nuPlan reactive (IDM-driven agents) |
| `IDMModifiedAgentsObservation` | interPlan (ego-aware IDM, assertive/cautious/mixed behaviors, stopped agents, pedestrians) |

---

## 6. Benchmarks — Which to Run and When

### 6.1 Decision flow

```
Need Val14 paper-comparable numbers?
  → Val14: scenario_filter=val14_split + closed_loop_reactive_agents

Need interactive / augmented traffic scenarios?
  → interPlan: default_interplan_benchmark + interPlan run_simulation.py

Need open-loop imitation error?
  → open_loop_boxes + separate aggregator

Need reasoning data for VLA training?
  → reasoning planners + reasoning_demonstration_callback
```

### 6.2 Benchmark comparison matrix

| Aspect | Val14 (tuplan_garage) | interPlan | nuPlan OLS |
|--------|----------------------|-----------|------------|
| Simulation type | Closed-loop reactive | Closed-loop reactive (modified IDM) | Open-loop (log replay) |
| Scenario source | 14 types × 100 tokens | 9 types × 335 tokens (full) / 80 (quick) | Challenge-defined |
| Entry point | `nuplan/.../run_simulation.py` | `interplan/.../run_simulation.py` | `nuplan/.../run_simulation.py` |
| Scenario builder | `nuplan` | `interplan` (modified scenarios) | `nuplan` |
| Aggregator | `WeightedAverageMetricAggregator` | `InterplanWeightedAverageMetricAggregator` | `WeightedAverageMetricAggregator` |
| Extra metrics | — | `lane_changes_to_goal`, `ego_sorts_*` | Open-loop L2/heading/miss-rate |
| Weighted sum denominator | 16 | 20 | 7 |
| Product metrics vary by type? | No | Yes | No |

### 6.3 Scenario types

**Val14** (14 types): `starting_left_turn`, `starting_right_turn`, `starting_straight_traffic_light_intersection_traversal`, `stopping_with_lead`, `high_lateral_acceleration`, `high_magnitude_speed`, `low_magnitude_speed`, `traversing_pickup_dropoff`, `waiting_for_pedestrian_to_cross`, `behind_long_vehicle`, `stationary_in_traffic`, `near_multiple_vehicles`, `changing_lane`, `following_lane_with_lead`

**interPlan** (9 types): `standard_modified_nuplan_scenario`, `low_traffic_density`, `medium_traffic_density`, `high_traffic_density`, `overtake_parked_vehicle`, `approaching_construction_zone`, `jaywalking_pedestrian`, `nudge_around_parked_vehicle`, `avoid_crashed_cars`

### 6.4 interPlan modification system

Scenario tokens are encoded as `base_token-suffix` where the suffix encodes:
- `d` + `l/m/h` → traffic density
- `g` + `l/r/s` → navigation goal direction
- `o` + `a/c/m` → IDM agent assertiveness (assertive/cautious/mixed)
- `a` + digit → agent count
- `s` + digits → special scenario index (maps to specific obstacle placements)

The `AgentsModifier` runtime applies these: spawning/deleting vehicles, placing stopped vehicles, cones, jaywalking pedestrians, and adjusting agent behaviors.

---

## 7. All Metrics — Semantics and Score Ranges

### 7.1 Closed-loop metrics (used by Val14 and interPlan)

**Product metrics** (gate the score — any zero kills the scenario score):

| Metric | Range | Semantics |
|--------|-------|-----------|
| `no_ego_at_fault_collisions` | {0, 0.5, 1} | 1 if no at-fault collisions; per-category penalty otherwise. VRU/vehicle thresholds = 0 (one collision → 0), object threshold = 1 (one → 0.5, two → 0). |
| `drivable_area_compliance` | {0, 1} | 1 if no ego corner ever ≥ 0.3m outside drivable area. |
| `ego_is_making_progress` | {0, 1} | 1 if ego achieves ≥ 20% of expert's route progress. |
| `driving_direction_compliance` | {0, 0.5, 1} | 1 if max wrong-way distance < 2m; 0.5 if < 6m; 0 if ≥ 6m. |

**Weighted metrics** (quality — continuous contribution):

| Metric | Weight | Range | Semantics |
|--------|--------|-------|-----------|
| `ego_progress_along_expert_route` | 5 | [0, 1] | Ratio of ego vs expert progress along expert's route; clamped, with 2m minimum threshold. |
| `time_to_collision_within_bound` | 5 | {0, 1} | 1 iff all timesteps have TTC > 0.95s (3s horizon, 0.1s step, constant-velocity projection). |
| `speed_limit_compliance` | 4 | [0, 1] | 1 if no violation; else soft penalty proportional to overspeed integral / (2.23 m/s × duration). |
| `ego_is_comfortable` | 2 | {0, 1} | 1 iff all kinematic bounds satisfied simultaneously. |

**Comfort bounds** (shared across benchmark metrics and PDMScorer):

| Quantity | Bound |
|----------|-------|
| Jerk magnitude | ±8.37 m/s³ |
| Lateral acceleration | ±4.89 m/s² |
| Longitudinal acceleration | [−4.05, 2.40] m/s² |
| Longitudinal jerk | ±4.13 m/s³ |
| Yaw acceleration | ±1.93 rad/s² |
| Yaw rate | ±0.95 rad/s |

### 7.2 interPlan-only metrics

| Metric | Weight/Role | Range | Semantics |
|--------|-------------|-------|-----------|
| `lane_changes_to_goal` | Weighted, w=4 | [0, 1] | 1 − (remaining / initial) lane changes; edge cases: 0.5 when initial=0 but current>0; 0.2607 fallback. |
| `ego_sorts_construction_zone` | Product (type-specific) | {0, 1} | 1 if ego progress ≥ max cone progress along expert route. |
| `ego_sorts_stopped_vehicle` | Product (type-specific) | {0, 1} | 1 if ego progress ≥ max stopped vehicle progress. |
| `ego_sorts_jaywalking_pedestrian` | Product (type-specific) | {0, 1} | 1 if ego progress ≥ max pedestrian endpoint progress. |

### 7.3 Open-loop metrics (OLS challenge only)

| Metric | Weight/Role | Score formula |
|--------|-------------|---------------|
| `planner_expert_average_l2_error_within_bound` | Weighted, w=1 | max(0, 1 − error/8m) |
| `planner_expert_final_l2_error_within_bound` | Weighted, w=1 | max(0, 1 − error/8m) |
| `planner_expert_average_heading_error_within_bound` | Weighted, w=2 | max(0, 1 − error/0.8rad) |
| `planner_expert_final_heading_error_within_bound` | Weighted, w=2 | max(0, 1 − error/0.8rad) |
| `planner_miss_rate_within_bound` | Product | 1 if miss rate ≤ 0.3 at all horizons |

### 7.4 Metric dependency chain

```
ego_lane_change_statistics (low-level, runs first)
  ├── no_ego_at_fault_collisions
  │     └── time_to_collision_within_bound
  ├── drivable_area_compliance
  ├── driving_direction_compliance
  └── speed_limit_compliance

ego_{jerk, lat_accel, lon_accel, lon_jerk, yaw_accel, yaw_rate} (low-level)
  └── ego_is_comfortable

ego_progress_along_expert_route (low-level + scored)
  ├── ego_is_making_progress
  └── ego_sorts_* (interPlan)
```

---

## 8. Score Computation — Full Algebra

### 8.1 Per-scenario score

Let **M** = product metrics, **W** = weighted metrics:

$$\text{score}_\text{scenario} = \left(\prod_{j \in M} m_j\right) \times \frac{\sum_{i \in W} w_i \cdot m_i}{\sum_{i \in W} w_i}$$

- Metrics with `None` scores are **skipped** entirely (contribute neither to numerator nor denominator).
- interPlan: **M** is selected per `scenario_type` from a dictionary with `"default"` fallback.

### 8.2 Weight budgets

| Benchmark | Weighted metrics | Denominator |
|-----------|-----------------|-------------|
| Val14 / CLS-R / CLS-NR | progress(5) + TTC(5) + speed(4) + comfort(2) | **16** |
| interPlan | progress(5) + TTC(5) + lane_changes_to_goal(4) + speed(4) + comfort(2) | **20** |
| OLS | avg_l2(1) + avg_heading(2) + final_l2(1) + final_heading(2) | **7** (with miss-rate as product) |

### 8.3 Per-scenario-type score

$$\text{score}_\text{type}(t) = \frac{1}{N_t}\sum_{j=1}^{N_t} \text{score}_\text{scenario}(j)$$

Simple average over scenarios of that type.

### 8.4 Final score

**nuPlan (Val14, CLS-R, CLS-NR, OLS):**

$$\text{score}_\text{final} = \frac{\sum_t \text{score}_\text{type}(t) \cdot N_t}{\sum_t N_t}$$

Scenario-count-weighted average across types.

**interPlan:**

$$\text{score}_\text{final} = \frac{\sum_t \text{score}_\text{type}(t) \cdot N_t \cdot W_t}{\sum_t N_t \cdot W_t}$$

With shipped config all $W_t = 1$, this is numerically identical to nuPlan.

### 8.5 Leaderboard combined score (nuPlan challenges)

$$\text{combined} = \frac{1}{3}\left(\text{score}_\text{OLS} + \text{score}_\text{CLS-NR} + \text{score}_\text{CLS-R}\right)$$

Simple arithmetic mean across the three challenge scores.

### 8.6 Worked example (interPlan, overtake_parked_vehicle)

Product metrics: `no_ego_at_fault_collisions`=1, `drivable_area_compliance`=1, `ego_is_making_progress`=1, `ego_sorts_stopped_vehicle`=1 → **product = 1.0**

Weighted: `ego_progress`=0.85(w=5), `TTC`=1.0(w=5), `lane_changes`=0.75(w=4), `speed_limit`=0.9(w=4), `comfort`=1.0(w=2) → **(4.25+5.0+3.0+3.6+2.0)/20 = 0.8925**

**Scenario score = 1.0 × 0.8925 = 0.8925**

If one collision with a vehicle: product = 0 × 1 × 1 × 1 = 0 → **score = 0.0** regardless of quality metrics.

---

## 9. Data Flow — Simulation to Final Score

```
┌─────────────────────────────────────────────────────────────────┐
│  1. Simulation.run() per scenario                              │
│     → SimulationHistory (all ego states + observations)        │
├─────────────────────────────────────────────────────────────────┤
│  2. MetricCallback.on_simulation_end()                         │
│     → MetricsEngine.compute(history, scenario, planner)        │
│     → Each metric: compute() → List[MetricStatistics]          │
│                     compute_score() → metric_score (float|None)│
│     → Serialized as scenario.pickle.temp                       │
├─────────────────────────────────────────────────────────────────┤
│  3. MetricFileCallback.on_run_simulation_end()                 │
│     → Reads all .pickle.temp files                             │
│     → Groups by metric_statistics_name                         │
│     → Writes one .parquet per metric                           │
├─────────────────────────────────────────────────────────────────┤
│  4. MetricAggregatorCallback                                   │
│     → Loads all .parquet metric files                          │
│     → _group_scenario_metrics: {scenario: {metric: score}}     │
│     → _compute_scenario_score: product × weighted_avg          │
│     → _group_scenario_type_metric: mean per type               │
│     → _group_final_score_metric: weighted mean across types    │
│     → Writes aggregator .parquet with final_score row          │
└─────────────────────────────────────────────────────────────────┘
```

### Reading the final score

```python
import pandas as pd
df = pd.read_parquet("aggregator_metric/<aggregator>_<timestamp>.parquet")
final = df.loc[df["scenario"] == "final_score", "score"].iloc[0]
```

Do not rely on `iloc[-1, -1]` — column order is not guaranteed.

---

## 10. Entry Points and Shell Scripts

### 10.1 Simulation

| Script / command | What it runs |
|-----------------|--------------|
| `nuplan/planning/script/run_simulation.py` | Standard nuPlan simulation (Val14, CLS-R/NR, OLS) |
| `interplan/planning/script/run_simulation.py` | interPlan benchmark (sets `ALLOW_ANY_BUILDER`, preprocesses tokens) |

### 10.2 Reasoning data generation

| Script | Planner | Simulation type | CoT mode |
|--------|---------|-----------------|----------|
| `nuplan/run_reasoning_production.sh` | `reasoning_idm_planner` | open_loop_boxes | Concise |
| `nuplan/run_reasoning_detailed_production.sh` | `reasoning_idm_planner` | open_loop_boxes | Detailed |
| `nuplan/run_reasoning_pdm_test.sh` | `reasoning_pdm_closed_planner` | closed_loop_nonreactive | String trace |
| `nuplan/run_reasoning_mobil_test.sh` | `idm_mobil_planner` | open_loop_boxes | String trace |
| `nuplan/run_reasoning_test.sh` | `reasoning_idm_planner` | open_loop_boxes | Concise (small test) |

### 10.3 Val14 (tuplan_garage)

All in `third_party/tuplan_garage/scripts/simulation/`:
`sim_pdm_closed.sh`, `sim_pdm_open.sh`, `sim_pdm_hybrid.sh`, `sim_gc_pgp.sh`, `sim_urban_driver.sh`, `sim_plancnn.sh`

### 10.4 interPlan

All in `third_party/interPlan/scripts/`:
`sim_pdm_closed.sh`, `sim_pdm_open.sh`, `sim_idm.sh`, `sim_idm_mobil.sh`, `sim_gc_pgp.sh`, `sim_urban_driver.sh`

### 10.5 Training

All in `third_party/tuplan_garage/scripts/training/`:
`train_gc_pgp.sh`, `train_pdm_open.sh`, `train_pdm_offset.sh`, `train_urban_driver.sh`, `train_plancnn.sh`

---

## 11. Training Infrastructure

The training stack is PyTorch Lightning–based, driven by `nuplan/planning/script/run_training.py`:

```
run_training.py (Hydra: py_func=train|test|cache)
  └── build_training_engine()
        ├── TorchModuleWrapper (model)
        ├── LightningDataModule (scenario dataset + feature preprocessing)
        ├── LightningModuleWrapper (objectives, metrics, optimizer)
        └── pl.Trainer (DDP, callbacks)
```

### Available models

| Model | Architecture | Training data |
|-------|-------------|---------------|
| `UrbanDriverOpenLoopModel` | Attention over vector map + agent subgraphs → trajectory MLP | nuPlan scenarios |
| `RasterModel` (PlanCNN) | CNN backbone (ResNet/etc.) on rasterized BEV → linear head | nuPlan scenarios |
| `LaneGCN` | Graph convolution on lane network + actor-lane attention | nuPlan scenarios |
| `PGPModel` (GC-PGP) | GRU + GAT encoder → traversal sampling → LVM decoder | nuPlan scenarios (two-phase) |
| `PDMOpenModel` | MLP on ego history + centerline | nuPlan scenarios |
| `PDMOffsetModel` | MLP on ego + centerline + PDM-Closed trajectory → residual | nuPlan scenarios |

### Feature preprocessing

Feature builders convert raw scenario data into tensor features: `VectorSetMapFeatureBuilder`, `GenericAgentsFeatureBuilder`, `RasterFeatureBuilder`, `PGPGraphMapFeatureBuilder`, `PDMFeatureBuilder`, etc. Feature caching is supported via `run_training.py --py_func=cache`.

---

## 12. Pitfalls and Operational Notes

### 12.1 Aggregation gotchas

1. **Aggregator keys must match metric `name`** from YAML config, not the Python class or filename. E.g., `speed_limit_compliance` in the aggregator vs `speed_limit_compliance_statistics.yaml`.

2. **Val14 aggregation** requires metric parquet paths to contain the string `closed_loop_reactive_agents` — this comes from `challenge_name` in the aggregator config. Mismatched `job_name` or output layout → aggregator sees zero files.

3. **interPlan `challenge_name: null`** means the aggregator ingests every parquet in the metric folder. Always isolate `output_dir` per experiment.

4. **None → 0.5 replacement**: interPlan's aggregator replaces `None` metric values with `0.5` in the aggregated table (for NuBoard compatibility). For analysis, use raw per-metric parquets.

5. **Weight denominator is dynamic**: Only non-`None`, non-excluded, non-multiplicative metrics contribute to `sum_weights`. If a metric is missing for some scenarios, the denominator shrinks.

### 12.2 interPlan-specific risks

6. **`multiple_metrics` type mismatch**: Base nuPlan uses `List[str]`; interPlan uses `Dict[str, List[str]]`. Same attribute name, different shape — misconfiguration silently falls through.

7. **Potential weighting bug**: In `InterplanWeightedAverageMetricAggregator._group_final_score_metric`, the scenario-type weight lookup uses `columns["scenario_type"][0]` — the first entry — inside a loop. If weights are non-uniform, some terms may be mis-weighted. Current config (all weights=1) is unaffected.

### 12.3 Reasoning pipeline notes

8. **Camera data required**: Reasoning data generation needs `scenario_builder.include_cameras=true` and sensor-enabled DB files. Missing cameras → empty image lists in output JSON.

9. **tuplan_garage on PYTHONPATH**: `ReasoningPDMClosedPlanner` dynamically adds `third_party/tuplan_garage` to `sys.path`. If the path is wrong or tuplan_garage isn't installed, import fails at runtime.

10. **Concise vs detailed is IDM-only**: The `reasoning_mode` toggle only affects IDM's `PlanningReasoning` text generation. PDM and MOBIL always emit string traces via `_step_reasoning`.

### 12.4 Debugging low scores

Priority order when investigating:

1. **Check multiplicative metrics first** — they can zero out the entire scenario score.
2. **Then weighted metrics** — progress and TTC have weight 5 (dominate the average).
3. **Scenario-type distribution** — uneven counts shift the final score.
4. **Per-metric parquets** — raw `metric_score` values before aggregation.
5. **interPlan None fills** — compare raw parquets vs aggregated table for discrepancies.

---

## 13. File Index

### Core infrastructure

| File | Purpose |
|------|---------|
| `nuplan/planning/script/run_simulation.py` | Main simulation entry |
| `nuplan/planning/script/run_training.py` | Training entry |
| `nuplan/planning/metrics/metric_engine.py` | Metric orchestration |
| `nuplan/planning/metrics/metric_result.py` | `MetricStatistics`, `Statistic`, `TimeSeries` |
| `nuplan/planning/metrics/aggregator/weighted_average_metric_aggregator.py` | Score aggregation |
| `nuplan/planning/metrics/evaluation_metrics/base/metric_base.py` | `MetricBase` with `compute_score()` |
| `nuplan/planning/simulation/simulation.py` | Simulation loop |
| `nuplan/planning/simulation/planner/abstract_planner.py` | Planner API |
| `nuplan/planning/simulation/planner/ml_planner/ml_planner.py` | Neural planner wrapper |
| `nuplan/planning/simulation/callback/metric_callback.py` | Metric computation trigger |
| `nuplan/planning/simulation/main_callback/metric_file_callback.py` | Pickle → parquet |
| `nuplan/planning/simulation/main_callback/metric_aggregator_callback.py` | Aggregation trigger |
| `nuplan/submission/evalai/leaderboard_writer.py` | Challenge score packaging |

### Reasoning (this repo's contributions)

| File | Purpose |
|------|---------|
| `nuplan/planning/simulation/planner/reasoning_idm_planner.py` | IDM with reasoning capture |
| `nuplan/planning/simulation/planner/reasoning_pdm_closed_planner.py` | PDM-Closed with reasoning capture |
| `nuplan/planning/simulation/callback/reasoning_demonstration_callback.py` | CoT data serialization |
| `nuplan/planning/simulation/reasoning_demonstration.py` | `ReasoningDemonstration` dataclass |
| `nuplan/planning/simulation/reasoning_trace.py` | `PlanningReasoning` text generation |
| `nuplan/run_reasoning_*.sh` | Production data generation scripts |
| `docs/reasoning_data_simulation.md` | Setup and usage documentation |

### tuplan_garage

| File | Purpose |
|------|---------|
| `tuplan_garage/.../pdm_planner/abstract_pdm_planner.py` | PDM route/map base |
| `tuplan_garage/.../pdm_planner/abstract_pdm_closed_planner.py` | Closed-loop proposal pipeline |
| `tuplan_garage/.../pdm_planner/pdm_closed_planner.py` | PDM-Closed planner |
| `tuplan_garage/.../pdm_planner/pdm_open_planner.py` | PDM-Open planner |
| `tuplan_garage/.../pdm_planner/pdm_hybrid_planner.py` | PDM-Hybrid planner |
| `tuplan_garage/.../pdm_planner/scoring/pdm_scorer.py` | Proposal scoring |
| `tuplan_garage/.../pdm_planner/scoring/pdm_comfort_metrics.py` | Comfort thresholds |
| `tuplan_garage/.../training/modeling/models/pgp/pgp_model.py` | GC-PGP model |
| `tuplan_garage/.../training/modeling/models/pdm_open_model.py` | PDM-Open model |
| `tuplan_garage/.../training/modeling/models/pdm_offset_model.py` | PDM-Offset model |
| `tuplan_garage/.../config/common/scenario_filter/val14_split.yaml` | Val14 benchmark |

### interPlan

| File | Purpose |
|------|---------|
| `interplan/planning/script/run_simulation.py` | interPlan simulation entry |
| `interplan/planning/metrics/aggregator/interplan_weighted_average_metric_aggregator.py` | Custom aggregator |
| `interplan/planning/metrics/evaluation_metrics/common/lane_changes_to_goal.py` | Lane change metric |
| `interplan/planning/metrics/evaluation_metrics/scenario_dependent/ego_sorts_obstacle.py` | Obstacle sorting metric |
| `interplan/planning/scenario_builder/nuplan_db/modified_nuplan_scenario.py` | Modified scenario class |
| `interplan/planning/scenario_builder/nuplan_db/modified_nuplan_scenario_builder.py` | Builder with modifications |
| `interplan/planning/scenario_builder/scenario_modifier/agents_modifier.py` | Runtime agent modifications |
| `interplan/planning/simulation/observation/idm_modified_agents.py` | IDM with ego awareness |
| `interplan/planning/simulation/planner/idm_mobil_planner.py` | MOBIL lane-change planner |
| `interplan/planning/utils/modifications_preprocessing.py` | Token suffix parsing |
| `interplan/.../config/simulation/metric_aggregator/benchmark_weighted_average.yaml` | interPlan aggregator config |
| `interplan/.../config/common/scenario_filter/benchmark_scenarios.yaml` | Full 335-token filter |

### Configs (YAML)

| Config | Purpose |
|--------|---------|
| `nuplan/.../metric_aggregator/closed_loop_reactive_agents_weighted_average.yaml` | CLS-R weights |
| `nuplan/.../metric_aggregator/closed_loop_nonreactive_agents_weighted_average.yaml` | CLS-NR weights |
| `nuplan/.../metric_aggregator/open_loop_boxes_weighted_average.yaml` | OLS weights |
| `nuplan/.../simulation_metric/simulation_closed_loop_reactive_agents.yaml` | CLS-R metric bundle |
| `nuplan/.../experiments/simulation/closed_loop_reactive_agents.yaml` | CLS-R experiment |
| `interplan/.../experiments/simulation/default_interplan_benchmark.yaml` | interPlan experiment |
| `interplan/.../simulation_metric/simulation_benchmark.yaml` | interPlan metric bundle |

---

*This document consolidates all findings from three prior benchmark summaries and a full codebase audit. It is descriptive of the workspace as of April 2026; re-verify after upstream code or config changes.*
