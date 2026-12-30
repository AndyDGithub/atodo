"""
Benchmark runner for atodo planning ablation study.

Usage:
    cd /home/andym/atodo
    source .venv/bin/activate
    python -m benchmark.runner [--models MODEL ...] [--tasks TASK_ID ...]

Runs each (model, planning_mode, task) combination, captures metrics,
and saves results to benchmark/results/<timestamp>.json.
"""

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# Ensure atodo is importable when run as a module from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from atodo.cli import _auto_planning
from atodo.graph import build_graph
from benchmark.tasks import TASKS, clean_bench_dir

RESULTS_DIR = Path(__file__).parent / "results"

# Default models: thinking model first, then non-thinking
DEFAULT_MODELS = [
    "gpt-oss:20b",
    "qwen2.5:7b",
    "phi4:14b",
]

# Model metadata for analysis
MODEL_META = {
    "gpt-oss:20b":  {"thinking": True,  "size_gb": 13.0},
    "phi4:14b":     {"thinking": False, "size_gb": 9.1},
    "qwen2.5:7b":  {"thinking": False, "size_gb": 4.7},
    "mistral:7b":   {"thinking": False, "size_gb": 4.4},
    "llama3.1:8b":  {"thinking": False, "size_gb": 4.9},
    "gemma3:12b":   {"thinking": False, "size_gb": 8.1},
    "gemma3:4b":    {"thinking": False, "size_gb": 3.3},
}


def _make_initial_state(prompt: str, model: str, planning_enabled: bool | None = None) -> dict:
    """Build initial state. planning_enabled=None → auto-detect from model size."""
    if planning_enabled is None:
        planning_enabled = _auto_planning(model)
    return {
        "prompt": prompt,
        "admin": True,
        "model": model,
        "working_dir": "/tmp",
        "context": "",
        "understanding": "",
        "plan": [],
        "planning_enabled": planning_enabled,
        "current_step_idx": 0,
        "retry_count": 0,
        "previous_failure": "",
        "step_results": [],
        "current_solution": None,
        "status": "running",
        "final_report": "",
        "global_iteration": 0,
        "global_max_iterations": 2,
        "iteration_history": [],
        "web_search_enabled": False,  # local tasks only — no web research
        "node_timings": {},
    }


def _extract_metrics(final_state: dict, total_time: float, task: dict, model: str, planning_enabled: bool) -> dict:
    step_results = final_state.get("step_results", [])
    node_timings = final_state.get("node_timings", {})

    total_cmds = sum(len(r.get("results", [])) for r in step_results)
    failed_cmds = sum(
        1
        for r in step_results
        for res in r.get("results", [])
        if res.get("returncode", 1) != 0
    )
    cmd_success_rate = (total_cmds - failed_cmds) / max(1, total_cmds)

    success = final_state.get("status") == "done"
    global_iterations = final_state.get("global_iteration", 1)

    # Verify output independently of what the agent reported
    try:
        verified = task["verify"]()
    except Exception:
        verified = False

    # Quality: success 70%, cmd success rate 20%, no replanning 10%
    replan_penalty = max(0, global_iterations - 1) / 2
    quality = (
        (1.0 if verified else 0.0) * 0.7
        + cmd_success_rate * 0.2
        + max(0.0, 1.0 - replan_penalty) * 0.1
    )

    meta = MODEL_META.get(model, {"thinking": False, "size_gb": 0})

    return {
        "task_id": task["id"],
        "task_complexity": task["complexity"],
        "model": model,
        "model_thinking": meta["thinking"],
        "model_size_gb": meta["size_gb"],
        "planning_enabled": planning_enabled,
        "agent_success": success,
        "verified": verified,
        "total_time_s": round(total_time, 2),
        "plan_time_s": round(node_timings.get("build_plan", 0), 2),
        "understand_time_s": round(node_timings.get("understand_request", 0), 2),
        "solve_time_s": round(node_timings.get("find_best_solution", 0), 2),
        "verify_time_s": round(node_timings.get("verify_step", 0), 2),
        "plan_steps": len(final_state.get("plan", [])),
        "total_commands": total_cmds,
        "failed_commands": failed_cmds,
        "cmd_success_rate": round(cmd_success_rate, 3),
        "global_iterations": global_iterations,
        "quality": round(quality, 3),
    }


def run_experiment(model: str, planning_enabled: bool, task: dict, run_idx: int, total_runs: int) -> dict:
    plan_label = "plan" if planning_enabled else "no-plan"
    print(f"\n{'='*70}")
    print(f"[{run_idx}/{total_runs}] model={model}  planning={planning_enabled}  task={task['id']}")
    print(f"{'='*70}")

    clean_bench_dir()
    graph = build_graph()
    initial_state = _make_initial_state(task["prompt"], model, planning_enabled)

    t0 = time.perf_counter()
    try:
        final_state = graph.invoke(initial_state)
        total_time = time.perf_counter() - t0
        metrics = _extract_metrics(final_state, total_time, task, model, planning_enabled)
        metrics["error"] = None
    except Exception as e:
        total_time = time.perf_counter() - t0
        print(f"\n  ⚠️  Run crashed: {e}")
        traceback.print_exc()
        metrics = {
            "task_id": task["id"],
            "task_complexity": task["complexity"],
            "model": model,
            "model_thinking": MODEL_META.get(model, {}).get("thinking", False),
            "model_size_gb": MODEL_META.get(model, {}).get("size_gb", 0),
            "planning_enabled": planning_enabled,
            "agent_success": False,
            "verified": False,
            "total_time_s": round(total_time, 2),
            "plan_time_s": 0,
            "understand_time_s": 0,
            "solve_time_s": 0,
            "verify_time_s": 0,
            "plan_steps": 0,
            "total_commands": 0,
            "failed_commands": 0,
            "cmd_success_rate": 0,
            "global_iterations": 0,
            "quality": 0.0,
            "error": str(e),
        }

    verified_icon = "✅" if metrics["verified"] else "❌"
    print(f"\n  Result: {verified_icon} verified={metrics['verified']}  quality={metrics['quality']:.3f}  time={metrics['total_time_s']:.1f}s")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="atodo planning ablation benchmark")
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS,
        help="Models to benchmark (default: gpt-oss:20b qwen2.5:7b phi4:14b)",
    )
    parser.add_argument(
        "--tasks", nargs="+", default=None,
        help="Task IDs to run (default: all). E.g. t1_echo_file t2_python_fib",
    )
    parser.add_argument(
        "--planning", choices=["both", "with", "without"], default="both",
        help="Which planning conditions to run (default: both)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSON path (default: benchmark/results/<timestamp>.json)",
    )
    args = parser.parse_args()

    tasks = [t for t in TASKS if args.tasks is None or t["id"] in args.tasks]
    if not tasks:
        print(f"No tasks matched {args.tasks}. Available: {[t['id'] for t in TASKS]}")
        sys.exit(1)

    planning_modes = []
    if args.planning in ("both", "with"):
        planning_modes.append(True)
    if args.planning in ("both", "without"):
        planning_modes.append(False)

    # Build experiment list
    experiments = [
        (model, planning_enabled, task)
        for model in args.models
        for planning_enabled in planning_modes
        for task in tasks
    ]
    total = len(experiments)
    print(f"\natodo benchmark — {total} runs across {len(args.models)} models × {len(planning_modes)} planning modes × {len(tasks)} tasks")
    estimated_min = total * 3  # rough 3 min per run
    print(f"Estimated time: ~{estimated_min}-{estimated_min*2} minutes\n")

    # Determine output path once before the loop (incremental saves reuse it)
    RESULTS_DIR.mkdir(exist_ok=True)
    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    partial_path = Path(args.output) if args.output else (RESULTS_DIR / f"{run_ts}_partial.json")

    results = []
    for i, (model, planning_enabled, task) in enumerate(experiments, 1):
        metrics = run_experiment(model, planning_enabled, task, i, total)
        results.append(metrics)

        # Save incrementally after each run
        partial_path.write_text(json.dumps(results, indent=2))

    # Finalize output: rename partial → timestamped final, or write to --output path
    if args.output:
        final_path = Path(args.output)
        final_path.write_text(json.dumps(results, indent=2))
        # partial_path == final_path here — do NOT unlink it
    else:
        final_path = RESULTS_DIR / f"{run_ts}.json"
        partial_path.rename(final_path)

    # Clean up only unrelated stray partial files
    for f in RESULTS_DIR.glob("*_partial.json"):
        f.unlink(missing_ok=True)

    print(f"\n\n{'='*70}")
    print(f"Benchmark complete. Results saved to: {final_path}")
    print(f"Run: python -m benchmark.analyze {final_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
