#!/usr/bin/env python3
"""Analyze job_summary.jsonl statistics."""

import json
import os
from collections import defaultdict
from pathlib import Path


def main():
    file_path = Path(os.environ.get("NUPLAN_EXP_ROOT", ".")) / "job_summary.jsonl"

    records = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    print(f"Total records: {len(records)}\n")

    # --- Overall stats ---
    total_succeeded = sum(r["succeeded"] for r in records)
    total_failed = sum(r["failed"] for r in records)
    print("=" * 50)
    print("Overall Statistics")
    print("=" * 50)
    print(f"  Total succeeded: {total_succeeded}")
    print(f"  Total failed:    {total_failed}")
    print(f"  Total tasks:     {total_succeeded + total_failed}")
    if total_succeeded + total_failed > 0:
        print(f"  Success rate:    {total_succeeded / (total_succeeded + total_failed) * 100:.1f}%")
    print()

    # --- By simulation ---
    print("=" * 50)
    print("By Simulation")
    print("=" * 50)
    sim_stats = defaultdict(lambda: {"succeeded": 0, "failed": 0, "count": 0})
    for r in records:
        sim = r["simulation"]
        sim_stats[sim]["succeeded"] += r["succeeded"]
        sim_stats[sim]["failed"] += r["failed"]
        sim_stats[sim]["count"] += 1
    for sim, stats in sorted(sim_stats.items()):
        total = stats["succeeded"] + stats["failed"]
        rate = stats["succeeded"] / total * 100 if total > 0 else 0
        print(f"  {sim:30s}  records={stats['count']:3d}  succeeded={stats['succeeded']:4d}  failed={stats['failed']:4d}  success_rate={rate:5.1f}%")
    print()

    # --- By planner ---
    print("=" * 50)
    print("By Planner")
    print("=" * 50)
    planner_stats = defaultdict(lambda: {"succeeded": 0, "failed": 0, "count": 0})
    for r in records:
        p = r["planner"]
        planner_stats[p]["succeeded"] += r["succeeded"]
        planner_stats[p]["failed"] += r["failed"]
        planner_stats[p]["count"] += 1
    for p, stats in sorted(planner_stats.items()):
        total = stats["succeeded"] + stats["failed"]
        rate = stats["succeeded"] / total * 100 if total > 0 else 0
        print(f"  {p:30s}  records={stats['count']:3d}  succeeded={stats['succeeded']:4d}  failed={stats['failed']:4d}  success_rate={rate:5.1f}%")
    print()

    # --- By status ---
    print("=" * 50)
    print("By Status")
    print("=" * 50)
    status_stats = defaultdict(lambda: {"succeeded": 0, "failed": 0, "count": 0})
    for r in records:
        s = r["status"]
        status_stats[s]["succeeded"] += r["succeeded"]
        status_stats[s]["failed"] += r["failed"]
        status_stats[s]["count"] += 1
    for s, stats in sorted(status_stats.items()):
        total = stats["succeeded"] + stats["failed"]
        rate = stats["succeeded"] / total * 100 if total > 0 else 0
        print(f"  {s:20s}  records={stats['count']:3d}  succeeded={stats['succeeded']:4d}  failed={stats['failed']:4d}  success_rate={rate:5.1f}%")
    print()

    # --- By exit_code ---
    print("=" * 50)
    print("By Exit Code")
    print("=" * 50)
    exit_stats = defaultdict(lambda: {"succeeded": 0, "failed": 0, "count": 0})
    for r in records:
        e = r["exit_code"]
        exit_stats[e]["succeeded"] += r["succeeded"]
        exit_stats[e]["failed"] += r["failed"]
        exit_stats[e]["count"] += 1
    for e, stats in sorted(exit_stats.items()):
        total = stats["succeeded"] + stats["failed"]
        rate = stats["succeeded"] / total * 100 if total > 0 else 0
        print(f"  exit_code={e:2d}  records={stats['count']:3d}  succeeded={stats['succeeded']:4d}  failed={stats['failed']:4d}  success_rate={rate:5.1f}%")
    print()

    # --- By scenario_type ---
    print("=" * 50)
    print("By Scenario Type")
    print("=" * 50)
    scenario_stats = defaultdict(lambda: {"succeeded": 0, "failed": 0, "count": 0})
    for r in records:
        st = r["scenario_type"]
        scenario_stats[st]["succeeded"] += r["succeeded"]
        scenario_stats[st]["failed"] += r["failed"]
        scenario_stats[st]["count"] += 1
    for st, stats in sorted(scenario_stats.items()):
        total = stats["succeeded"] + stats["failed"]
        rate = stats["succeeded"] / total * 100 if total > 0 else 0
        print(f"  {st:50s}  records={stats['count']:3d}  succeeded={stats['succeeded']:4d}  failed={stats['failed']:4d}  success_rate={rate:5.1f}%")
    print()

    # --- Cross-tab: planner x simulation ---
    print("=" * 50)
    print("Cross-tab: Planner x Simulation")
    print("=" * 50)
    cross_stats = defaultdict(lambda: {"succeeded": 0, "failed": 0, "count": 0})
    for r in records:
        key = (r["planner"], r["simulation"])
        cross_stats[key]["succeeded"] += r["succeeded"]
        cross_stats[key]["failed"] += r["failed"]
        cross_stats[key]["count"] += 1
    for (planner, sim), stats in sorted(cross_stats.items()):
        total = stats["succeeded"] + stats["failed"]
        rate = stats["succeeded"] / total * 100 if total > 0 else 0
        print(f"  {planner:30s} | {sim:25s} | records={stats['count']:3d} | succeeded={stats['succeeded']:4d} | failed={stats['failed']:4d} | success_rate={rate:5.1f}%")
    print()

    # --- Cross-tab: planner x status ---
    print("=" * 50)
    print("Cross-tab: Planner x Status")
    print("=" * 50)
    cross_stats2 = defaultdict(lambda: {"succeeded": 0, "failed": 0, "count": 0})
    for r in records:
        key = (r["planner"], r["status"])
        cross_stats2[key]["succeeded"] += r["succeeded"]
        cross_stats2[key]["failed"] += r["failed"]
        cross_stats2[key]["count"] += 1
    for (planner, status), stats in sorted(cross_stats2.items()):
        total = stats["succeeded"] + stats["failed"]
        rate = stats["succeeded"] / total * 100 if total > 0 else 0
        print(f"  {planner:30s} | {status:20s} | records={stats['count']:3d} | succeeded={stats['succeeded']:4d} | failed={stats['failed']:4d} | success_rate={rate:5.1f}%")
    print()


if __name__ == "__main__":
    main()
