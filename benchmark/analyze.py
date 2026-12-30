"""
Pareto analysis for atodo planning ablation benchmark results.

Usage:
    python -m benchmark.analyze benchmark/results/<file>.json
    python -m benchmark.analyze benchmark/results/<file>.json --plot   # requires matplotlib
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load(path: str) -> list[dict]:
    return json.loads(Path(path).read_text())


def _config_key(r: dict) -> tuple:
    return (r["model"], r["planning_enabled"])


def _aggregate(results: list[dict]) -> list[dict]:
    """Average metrics across tasks for each (model, planning_enabled) config."""
    by_config: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        by_config[_config_key(r)].append(r)

    rows = []
    for (model, planning), runs in by_config.items():
        n = len(runs)
        rows.append({
            "model": model,
            "planning_enabled": planning,
            "model_thinking": runs[0]["model_thinking"],
            "model_size_gb": runs[0]["model_size_gb"],
            "n_runs": n,
            "success_rate": round(sum(r["verified"] for r in runs) / n, 3),
            "quality_mean": round(sum(r["quality"] for r in runs) / n, 3),
            "total_time_mean": round(sum(r["total_time_s"] for r in runs) / n, 1),
            "plan_time_mean": round(sum(r["plan_time_s"] for r in runs) / n, 1),
            "plan_time_frac": round(
                sum(r["plan_time_s"] for r in runs) / max(1, sum(r["total_time_s"] for r in runs)), 3
            ),
            "solve_time_mean": round(sum(r["solve_time_s"] for r in runs) / n, 1),
            "cmd_success_rate": round(sum(r["cmd_success_rate"] for r in runs) / n, 3),
            "plan_steps_mean": round(sum(r["plan_steps"] for r in runs) / n, 1),
        })

    # Sort by quality descending, then time ascending
    return sorted(rows, key=lambda x: (-x["quality_mean"], x["total_time_mean"]))


def _pareto_front(configs: list[dict]) -> list[dict]:
    """Return configs on the Pareto front (max quality, min time)."""
    front = []
    for c in configs:
        dominated = False
        for other in configs:
            if other is c:
                continue
            # other dominates c if it's at least as good in all objectives and strictly better in one
            if (other["quality_mean"] >= c["quality_mean"]
                    and other["total_time_mean"] <= c["total_time_mean"]
                    and (other["quality_mean"] > c["quality_mean"]
                         or other["total_time_mean"] < c["total_time_mean"])):
                dominated = True
                break
        if not dominated:
            front.append(c)
    return sorted(front, key=lambda x: x["quality_mean"], reverse=True)


def _planning_impact(results: list[dict]) -> list[dict]:
    """Compare with-plan vs without-plan for each model."""
    by_model: dict[str, dict] = defaultdict(lambda: {"with": [], "without": []})
    for r in results:
        key = "with" if r["planning_enabled"] else "without"
        by_model[r["model"]][key].append(r)

    rows = []
    for model, data in by_model.items():
        with_runs = data["with"]
        wo_runs = data["without"]
        if not with_runs or not wo_runs:
            continue

        def mean(runs, field):
            return sum(r[field] for r in runs) / len(runs)

        q_with = mean(with_runs, "quality")
        q_wo = mean(wo_runs, "quality")
        t_with = mean(with_runs, "total_time_s")
        t_wo = mean(wo_runs, "total_time_s")
        plan_t = mean(with_runs, "plan_time_s")

        rows.append({
            "model": model,
            "quality_with_plan": round(q_with, 3),
            "quality_without_plan": round(q_wo, 3),
            "quality_delta": round(q_with - q_wo, 3),
            "time_with_plan_s": round(t_with, 1),
            "time_without_plan_s": round(t_wo, 1),
            "time_delta_s": round(t_with - t_wo, 1),
            "plan_overhead_s": round(plan_t, 1),
            "plan_overhead_pct": round(plan_t / max(1, t_with) * 100, 1),
        })
    return sorted(rows, key=lambda x: -x["quality_delta"])


# ── ASCII rendering ────────────────────────────────────────────────────────────

def _fmt_bool(b: bool) -> str:
    return "yes" if b else "no"


def _print_table(title: str, rows: list[dict], cols: list[tuple[str, str, int]]) -> None:
    """cols: list of (key, header, width)"""
    print(f"\n{'─'*70}")
    print(f"  {title}")
    print(f"{'─'*70}")
    header = "  ".join(h.ljust(w) for _, h, w in cols)
    print(header)
    print("  ".join("-" * w for _, _, w in cols))
    for row in rows:
        line = "  ".join(str(row.get(k, "")).ljust(w) for k, _, w in cols)
        print(line)


def _ascii_pareto(configs: list[dict], front: list[dict]) -> None:
    """Plot quality vs time as ASCII scatter."""
    if not configs:
        return

    q_vals = [c["quality_mean"] for c in configs]
    t_vals = [c["total_time_mean"] for c in configs]
    q_min, q_max = min(q_vals), max(q_vals)
    t_min, t_max = min(t_vals), max(t_vals)

    width, height = 60, 20
    q_range = max(q_max - q_min, 0.01)
    t_range = max(t_max - t_min, 1.0)

    grid = [[" "] * width for _ in range(height)]
    front_keys = {(_config_key(c)) for c in front}

    for c in configs:
        x = int((c["total_time_mean"] - t_min) / t_range * (width - 1))
        y = int((c["quality_mean"] - q_min) / q_range * (height - 1))
        y = (height - 1) - y  # flip Y so higher quality = top
        x = max(0, min(width - 1, x))
        y = max(0, min(height - 1, y))
        symbol = "★" if _config_key(c) in front_keys else "·"
        grid[y][x] = symbol

    print(f"\n{'─'*70}")
    print("  ASCII Pareto scatter  (quality ↑ vs time →)  ★ = Pareto-optimal")
    print(f"{'─'*70}")
    print(f"  quality")
    print(f"  {q_max:.2f} ┤")
    for i, row in enumerate(grid):
        label = f"       ├ " if i not in (0, height - 1) else ("       │ " if i == 0 else f"  {q_min:.2f} ┤")
        if i == 0:
            label = f"       │ "
        if i == height - 1:
            label = f"  {q_min:.2f} ┤"
        print(label + "".join(row))
    tick_line = "  " + " " * 9 + f"{t_min:.0f}s".ljust(int(width / 2)) + f"{t_max:.0f}s"
    print("       └" + "─" * width)
    print(tick_line)
    print("           time (seconds) →")


def _try_matplotlib_plot(configs: list[dict], front: list[dict], output_png: str | None) -> None:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("\n  (matplotlib not installed — skipping PNG plot; showing ASCII above)")
        return

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = {}
    palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf"]
    for i, model in enumerate(sorted({c["model"] for c in configs})):
        colors[model] = palette[i % len(colors)]

    front_keys = {_config_key(c) for c in front}

    for c in configs:
        color = colors.get(c["model"], "gray")
        marker = "D" if c["planning_enabled"] else "o"
        on_front = _config_key(c) in front_keys
        ax.scatter(
            c["total_time_mean"], c["quality_mean"],
            color=color, marker=marker,
            s=180 if on_front else 80,
            edgecolors="black" if on_front else "none",
            linewidths=2 if on_front else 0,
            zorder=3 if on_front else 2,
        )
        label = f"{c['model']}\n{'plan' if c['planning_enabled'] else 'no-plan'}"
        ax.annotate(label, (c["total_time_mean"], c["quality_mean"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=7)

    # Draw Pareto front line
    if front:
        fx = [c["total_time_mean"] for c in sorted(front, key=lambda x: x["total_time_mean"])]
        fy = [c["quality_mean"] for c in sorted(front, key=lambda x: x["total_time_mean"])]
        ax.step(fx, fy, where="post", color="black", linestyle="--", linewidth=1.5, alpha=0.6, label="Pareto front")

    model_patches = [mpatches.Patch(color=colors[m], label=m) for m in sorted(colors)]
    shape_patches = [
        mpatches.Patch(facecolor="gray", label="◆ with plan"),
        mpatches.Patch(facecolor="white", edgecolor="gray", label="● no plan"),
    ]
    ax.legend(handles=model_patches + shape_patches, fontsize=8, loc="lower right")

    ax.set_xlabel("Mean total time (seconds)", fontsize=11)
    ax.set_ylabel("Mean quality score", fontsize=11)
    ax.set_title("atodo Planning Ablation — Pareto Front\n(quality vs time, black border = Pareto-optimal)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    if output_png:
        plt.tight_layout()
        plt.savefig(output_png, dpi=150)
        print(f"\n  Plot saved to: {output_png}")
    else:
        plt.tight_layout()
        plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Analyze atodo benchmark results + Pareto front")
    parser.add_argument("results_json", help="Path to benchmark results JSON")
    parser.add_argument("--plot", action="store_true", help="Show/save matplotlib Pareto plot")
    parser.add_argument("--png", default=None, help="Save plot to PNG file instead of displaying")
    args = parser.parse_args()

    results = _load(args.results_json)
    print(f"\nLoaded {len(results)} runs from {args.results_json}")

    configs = _aggregate(results)
    front = _pareto_front(configs)
    impact = _planning_impact(results)

    # ── Table 1: All configurations ──────────────────────────────────────────
    display_configs = [{**c, "planning_enabled": _fmt_bool(c["planning_enabled"])} for c in configs]
    _print_table(
        "All configurations (sorted by quality ↓)",
        display_configs,
        [
            ("model",             "Model",          20),
            ("planning_enabled",  "Plan",           5),
            ("n_runs",            "N",              3),
            ("success_rate",      "Succ%",          6),
            ("quality_mean",      "Quality",        8),
            ("total_time_mean",   "Time(s)",        8),
            ("plan_time_mean",    "PlanT(s)",       9),
            ("plan_time_frac",    "Plan%",          6),
            ("plan_steps_mean",   "Steps",          6),
            ("cmd_success_rate",  "CmdOK%",         7),
        ],
    )

    # ── Table 2: Pareto front ─────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("  Pareto-optimal configurations (max quality, min time)")
    print(f"{'─'*70}")
    for c in front:
        plan_label = "with-plan" if c["planning_enabled"] else "no-plan"
        thinking = "thinking" if c["model_thinking"] else "standard"
        print(f"  ★  {c['model']:<20} {plan_label:<10} | quality={c['quality_mean']:.3f}  time={c['total_time_mean']:.0f}s  ({thinking}, {c['model_size_gb']}GB)")

    # ── Table 3: Planning impact per model ───────────────────────────────────
    _print_table(
        "Planning impact: with-plan vs no-plan (sorted by quality gain)",
        impact,
        [
            ("model",                   "Model",         20),
            ("quality_with_plan",       "Q(plan)",        8),
            ("quality_without_plan",    "Q(noplan)",      9),
            ("quality_delta",           "ΔQ",             5),
            ("time_with_plan_s",        "T(plan)s",       9),
            ("time_without_plan_s",     "T(noplan)s",     10),
            ("time_delta_s",            "ΔT(s)",          6),
            ("plan_overhead_s",         "PlanOH(s)",      10),
            ("plan_overhead_pct",       "PlanOH%",        9),
        ],
    )

    # ── ASCII Pareto scatter ─────────────────────────────────────────────────
    # Rebuild configs without stringified planning_enabled for the scatter
    configs_raw = _aggregate(results)
    _ascii_pareto(configs_raw, front)

    # ── Recommendations ──────────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("  Recommendations based on Pareto front")
    print(f"{'─'*70}")
    if front:
        best_quality = max(front, key=lambda x: x["quality_mean"])
        best_speed = min(front, key=lambda x: x["total_time_mean"])
        print(f"  Best quality : {best_quality['model']} ({'plan' if best_quality['planning_enabled'] else 'no-plan'}) — quality={best_quality['quality_mean']:.3f}")
        print(f"  Best speed   : {best_speed['model']} ({'plan' if best_speed['planning_enabled'] else 'no-plan'}) — time={best_speed['total_time_mean']:.0f}s")

    # Planning impact summary
    if impact:
        avg_delta_q = sum(r["quality_delta"] for r in impact) / len(impact)
        avg_overhead = sum(r["plan_overhead_pct"] for r in impact) / len(impact)
        thinking_impact = [r for r in impact if any(
            c["model"] == r["model"] and c["model_thinking"] for c in configs_raw
        )]
        standard_impact = [r for r in impact if not any(
            c["model"] == r["model"] and c["model_thinking"] for c in configs_raw
        )]
        print(f"\n  Planning overhead (avg): {avg_overhead:.1f}% of total time")
        print(f"  Quality gain from planning (avg): Δ{avg_delta_q:+.3f}")
        if thinking_impact:
            tq = sum(r["quality_delta"] for r in thinking_impact) / len(thinking_impact)
            print(f"  Planning benefit — thinking models: Δ{tq:+.3f}")
        if standard_impact:
            sq = sum(r["quality_delta"] for r in standard_impact) / len(standard_impact)
            print(f"  Planning benefit — standard models: Δ{sq:+.3f}")

    print()

    if args.plot or args.png:
        _try_matplotlib_plot(configs_raw, front, args.png)


if __name__ == "__main__":
    main()
