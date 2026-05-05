"""
Export nuPlan simulation metrics to CSV files.

One CSV per simulation setup (closed_loop_nonreactive_agents,
closed_loop_reactive_agents, open_loop_boxes). Each row is one
scenario × planner combination with:
  - ID fields: scenario, log_name, scenario_type, planner_name
  - Weighted aggregate score (from aggregator_metric/)
  - Per-metric scores as columns (from aggregator_metric/)
  - Detailed sub-statistics from each metric (from metrics/*.parquet),
    e.g. number_of_all_at_fault_collisions, min_time_to_collision,
    expert_total_progress_along_route, max_ego_jerk, etc.

Type-average and final_score rows from the aggregator are excluded —
only per-scenario rows are written.

Usage:
    python nuplan/export_metrics_to_csv.py \
        --sim_root /path/to/exp/simulation \
        --output_dir ./metric_csvs
"""

import argparse
import glob
import os

import pandas as pd


# Columns produced by the aggregator that form the base of each CSV row.
AGGREGATOR_SCORE_COLS = [
    "corners_in_drivable_area",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "ego_is_comfortable",
    "ego_is_making_progress",
    "ego_jerk",
    "ego_lane_change",
    "ego_lat_acceleration",
    "ego_lon_acceleration",
    "ego_lon_jerk",
    "ego_progress_along_expert_route",
    "ego_yaw_acceleration",
    "ego_yaw_rate",
    "no_ego_at_fault_collisions",
    "speed_limit_compliance",
    "time_to_collision_within_bound",
]

ID_COLS = ["scenario", "log_name", "scenario_type", "planner_name"]


# ---------------------------------------------------------------------------
# Aggregator loading
# ---------------------------------------------------------------------------

def load_aggregator_parquets(agg_dir: str) -> pd.DataFrame:
    """Load, concatenate, and deduplicate all aggregator parquets."""
    files = sorted(glob.glob(os.path.join(agg_dir, "*.parquet")))
    if not files:
        return pd.DataFrame()

    combined = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    # Keep only per-scenario rows: type-avg / final_score rows have log_name == None.
    per_scenario = combined[combined["log_name"].notna()].copy()
    per_scenario = per_scenario.drop_duplicates(subset=["scenario", "planner_name"])
    return per_scenario


# ---------------------------------------------------------------------------
# Detailed metric stat loading
# ---------------------------------------------------------------------------

def load_metric_stats(metrics_dir: str) -> pd.DataFrame:
    """
    Load per-metric parquets and return a wide DataFrame keyed by
    (scenario_name, planner_name) with one column per stat value.

    Prefers the sibling ``scenario_metrics/`` directory when present —
    it accumulates one timestamped file per batch so all scenarios are
    covered. Falls back to ``metrics/`` (last batch only) when
    ``scenario_metrics/`` is absent or empty.

    Only *_stat_value columns are kept (type/unit columns are dropped).
    Column names become the stat name without the _stat_value suffix.
    Columns whose name would duplicate an aggregator score column are
    skipped since the aggregator already carries that value.
    """
    # Prefer scenario_metrics/ (all batches) over metrics/ (last batch only).
    scenario_metrics_dir = os.path.join(os.path.dirname(metrics_dir), "scenario_metrics")
    if os.path.isdir(scenario_metrics_dir) and glob.glob(os.path.join(scenario_metrics_dir, "*.parquet")):
        source_dir = scenario_metrics_dir
        source_label = "scenario_metrics"
    else:
        source_dir = metrics_dir
        source_label = "metrics"

    files = sorted(glob.glob(os.path.join(source_dir, "*.parquet")))
    if not files:
        return pd.DataFrame()

    # Group files by metric name so that multiple timestamped files from
    # scenario_metrics/ are concatenated before being treated as one metric.
    metric_name_to_files: dict = {}
    for fpath in files:
        basename = os.path.basename(fpath)
        # Strip timestamp suffix produced by scenario_metrics/ writes:
        # "no_ego_at_fault_collisions_2026.04.14.15.50.31.parquet" → metric name
        # For plain metrics/ files the name has no timestamp, so strip only .parquet.
        name_no_ext = basename[: -len(".parquet")]
        # A timestamp has the form YYYY.MM.DD.HH.MM.SS (19 chars).
        if len(name_no_ext) > 20 and name_no_ext[-19].isdigit() and name_no_ext[-20] == "_":
            metric_name = name_no_ext[:-20]
        else:
            metric_name = name_no_ext
        metric_name_to_files.setdefault(metric_name, []).append(fpath)

    metric_frames = []
    for metric_name, fpaths in sorted(metric_name_to_files.items()):
        raw = pd.concat([pd.read_parquet(fp) for fp in fpaths], ignore_index=True)

        stat_value_cols = [c for c in raw.columns if c.endswith("_stat_value")]
        if not stat_value_cols:
            continue

        # Rename: strip _stat_value suffix so the column name is the stat name.
        rename_map = {c: c[: -len("_stat_value")] for c in stat_value_cols}
        keep = raw[["scenario_name", "planner_name"] + stat_value_cols].copy()
        keep = keep.rename(columns={"scenario_name": "scenario", **rename_map})

        # Drop columns that duplicate aggregator score columns (already present
        # in the aggregator parquet with the same name and value).
        keep = keep.drop(
            columns=[c for c in keep.columns if c in set(AGGREGATOR_SCORE_COLS)],
            errors="ignore",
        )
        # Deduplicate: keep first occurrence per (scenario, planner_name).
        keep = keep.drop_duplicates(subset=["scenario", "planner_name"])
        metric_frames.append(keep)

    if not metric_frames:
        return pd.DataFrame()

    # Wide-join all metric stats on (scenario, planner_name). When two metric
    # files produce the same stat column name, keep the first occurrence.
    base = metric_frames[0]
    for mf in metric_frames[1:]:
        new_cols = [c for c in mf.columns if c not in base.columns]
        if not new_cols:
            continue
        base = base.merge(
            mf[["scenario", "planner_name"] + new_cols],
            on=["scenario", "planner_name"],
            how="outer",
        )

    print(f"    (detail stats source: {source_label}, {len(base)} scenarios covered)")
    return base


# ---------------------------------------------------------------------------
# Per-planner assembly
# ---------------------------------------------------------------------------

def load_planner(setup_dir: str, planner: str) -> pd.DataFrame:
    """Load and merge aggregator + metric stats for one planner."""
    agg_dir = os.path.join(setup_dir, planner, "aggregator_metric")
    metrics_dir = os.path.join(setup_dir, planner, "metrics")

    agg = load_aggregator_parquets(agg_dir)
    if agg.empty:
        print(f"  [warn] no aggregator data for {planner}")
        return pd.DataFrame()

    stats = load_metric_stats(metrics_dir)

    if not stats.empty:
        agg = agg.merge(stats, on=["scenario", "planner_name"], how="left")
        # Drop _y columns that duplicated existing aggregator columns; rename _x back.
        y_cols = [c for c in agg.columns if c.endswith("_y")]
        x_cols = [c for c in agg.columns if c.endswith("_x")]
        agg = agg.drop(columns=y_cols)
        agg = agg.rename(columns={c: c[:-2] for c in x_cols})

    print(
        f"  {planner}: {len(agg)} scenarios, "
        f"{agg['scenario_type'].nunique()} types, "
        f"{len(agg.columns)} columns total"
    )
    return agg


# ---------------------------------------------------------------------------
# Setup collection
# ---------------------------------------------------------------------------

def collect_setup(sim_root: str, setup_name: str) -> pd.DataFrame:
    """Collect per-scenario rows for all planners under one setup."""
    setup_dir = os.path.join(sim_root, setup_name)
    if not os.path.isdir(setup_dir):
        print(f"  [skip] directory not found: {setup_dir}")
        return pd.DataFrame()

    planners = sorted(os.listdir(setup_dir))
    if not planners:
        print(f"  [skip] no planner directories in {setup_dir}")
        return pd.DataFrame()

    frames = [load_planner(setup_dir, p) for p in planners]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# CSV formatting
# ---------------------------------------------------------------------------

def build_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Order columns: ID → aggregator scores → score → detail stats."""
    present_scores = [c for c in AGGREGATOR_SCORE_COLS if c in df.columns]
    fixed = ID_COLS + present_scores + ["score"]
    fixed = [c for c in fixed if c in df.columns]
    detail = sorted(c for c in df.columns if c not in set(fixed) and c not in
                    {"num_scenarios", "aggregator_type"})
    out = df[fixed + detail].copy()
    out = out.sort_values(["scenario_type", "planner_name", "scenario"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sim_root",
        default="./exp/simulation",
        help="Root directory containing the three simulation setup folders (open_loop_boxes, closed_loop_*).",
    )
    parser.add_argument(
        "--output_dir",
        default="./metric_csvs",
        help="Directory to write the output CSV files (created if needed).",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    setups = [
        "open_loop_boxes",
        "closed_loop_nonreactive_agents",
        "closed_loop_reactive_agents",
    ]

    for setup in setups:
        print(f"\n=== {setup} ===")
        df = collect_setup(args.sim_root, setup)

        if df.empty:
            print(f"  [skip] no data found for {setup}")
            continue

        out = build_csv(df)
        csv_path = os.path.join(args.output_dir, f"{setup}.csv")
        out.to_csv(csv_path, index=False)
        print(f"  -> wrote {len(out)} rows x {len(out.columns)} cols to {csv_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
