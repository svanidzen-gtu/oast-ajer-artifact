#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data" / "results"
TABLE_DIR = ROOT / "outputs" / "tables"
NOTES_DIR = ROOT / "outputs" / "notes"

NUMERIC_COLUMNS = [
    "build_ms",
    "query_total_ms",
    "avg_query_us",
    "p50_query_us",
    "p95_query_us",
    "p99_query_us",
    "combine_calls_per_query",
    "estimated_cost_per_query",
    "measured_combine_us_per_query",
    "bytes_touched_per_query",
    "update_avg_us",
    "update_combine_calls",
    "update_estimated_cost",
    "memory_units",
    "node_count",
    "height",
]


def read_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row: Dict[str, Any], key: str) -> float:
    return float(row[key])


def scenario_key(row: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    return (
        row["monoid"],
        row["distribution"],
        row["train_workload"],
        row["test_workload"],
        row["n"],
    )


def scenario_label(key: Tuple[str, str, str, str, str]) -> str:
    monoid, dist, train, test, n = key
    monoid = monoid.replace("_", " ")
    dist = dist.replace("_", " ")
    train = train.replace("_", " ")
    test = test.replace("_", " ")
    if train == test:
        return f"{monoid}; {dist}; {test}; n={n}"
    return f"{monoid}; {dist}; train {train} -> test {test}; n={n}"


def is_learned_family(layout: str) -> bool:
    return layout == "learned" or layout.startswith("learned_")


def mean(values: Sequence[float]) -> float:
    return sum(values) / max(1, len(values))


def stdev(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(x: float, digits: int = 2) -> str:
    if math.isinf(x) or math.isnan(x):
        return "n/a"
    return f"{x:.{digits}f}"


def fmt_pm(avg: float, sd: float, digits: int = 2) -> str:
    return f"{fmt(avg, digits)} +/- {fmt(sd, digits)}"


def aggregate_layout(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        raise ValueError("cannot aggregate empty layout")
    out: Dict[str, Any] = {
        "layout": rows[0]["layout"],
        "seeds": len({row["seed"] for row in rows}),
        "selected_layout": rows[0].get("selected_layout", ""),
    }
    for key in NUMERIC_COLUMNS:
        values = [f(row, key) for row in rows]
        out[key] = mean(values)
        out[f"{key}_sd"] = stdev(values)
    return out


def write_markdown_table(path: Path, headers: List[str], rows: Iterable[List[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-file", default="results.csv")
    parser.add_argument("--correctness-file", default="correctness.csv")
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()

    results_path = RESULT_DIR / args.results_file
    correctness_path = RESULT_DIR / args.correctness_file
    rows = read_rows(results_path)
    correctness = read_rows(correctness_path) if correctness_path.exists() else []
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    by_scenario_layout: Dict[Tuple[Tuple[str, str, str, str, str], str], List[Dict[str, Any]]] = defaultdict(list)
    by_scenario: Dict[Tuple[str, str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = scenario_key(row)
        by_scenario_layout[(key, row["layout"])].append(row)
        by_scenario[key].append(row)

    main_rows: List[List[str]] = []
    speedup_rows: List[List[str]] = []
    layout_rows: List[List[str]] = []
    oracle_rows: List[List[str]] = []
    claim_rows: List[str] = []

    for key, group in sorted(by_scenario.items()):
        label = scenario_label(key)
        layout_names = sorted({row["layout"] for row in group})
        aggregates = {layout: aggregate_layout(by_scenario_layout[(key, layout)]) for layout in layout_names}
        balanced = aggregates.get("balanced")
        learned = aggregates.get("learned")
        learned_family = [agg for layout, agg in aggregates.items() if is_learned_family(layout)]
        if not balanced or not learned or not learned_family:
            continue
        best = min(aggregates.values(), key=lambda agg: agg["avg_query_us"])
        best_learned = min(learned_family, key=lambda agg: agg["avg_query_us"])
        learned_speedup = balanced["avg_query_us"] / max(1e-9, learned["avg_query_us"])
        best_learned_speedup = balanced["avg_query_us"] / max(1e-9, best_learned["avg_query_us"])
        iterative = aggregates.get("iterative")
        iterative_speedup = balanced["avg_query_us"] / max(1e-9, iterative["avg_query_us"]) if iterative else float("nan")
        main_rows.append(
            [
                label,
                str(best_learned["seeds"]),
                fmt_pm(balanced["avg_query_us"], balanced["avg_query_us_sd"]),
                fmt_pm(learned["avg_query_us"], learned["avg_query_us_sd"]),
                fmt(learned_speedup),
                best_learned["layout"],
                fmt_pm(best_learned["avg_query_us"], best_learned["avg_query_us_sd"]),
                fmt(best_learned_speedup),
                fmt(iterative_speedup),
                best["layout"],
                fmt(best["avg_query_us"]),
            ]
        )
        speedup_rows.append(
            [
                label,
                best_learned["layout"],
                fmt(best_learned_speedup),
                fmt(iterative_speedup),
                fmt(best_learned["estimated_cost_per_query"]),
                fmt(best_learned["combine_calls_per_query"]),
                fmt(best_learned["build_ms"]),
                fmt(best_learned["update_avg_us"]),
                fmt(best_learned["memory_units"], 0),
                fmt(best_learned["height"], 0),
            ]
        )
        claim_rows.append(
            f"- {label}: best learned-family speedup {fmt(best_learned_speedup)}x over balanced "
            f"({best_learned['layout']}, {best_learned['seeds']} seed(s))."
        )
        if "oracle_dp" in aggregates:
            oracle = aggregates["oracle_dp"]
            oracle_rows.append(
                [
                    label,
                    fmt_pm(oracle["avg_query_us"], oracle["avg_query_us_sd"]),
                    best_learned["layout"],
                    fmt_pm(best_learned["avg_query_us"], best_learned["avg_query_us_sd"]),
                    fmt(best_learned["avg_query_us"] / max(1e-9, oracle["avg_query_us"])),
                    fmt_pm(balanced["avg_query_us"], balanced["avg_query_us_sd"]),
                    fmt(balanced["avg_query_us"] / max(1e-9, oracle["avg_query_us"])),
                ]
            )
        for layout in sorted(aggregates.values(), key=lambda agg: agg["avg_query_us"]):
            layout_rows.append(
                [
                    label,
                    layout["layout"],
                    str(layout["seeds"]),
                    fmt_pm(layout["avg_query_us"], layout["avg_query_us_sd"]),
                    fmt_pm(layout["p95_query_us"], layout["p95_query_us_sd"]),
                    fmt_pm(layout["p99_query_us"], layout["p99_query_us_sd"]),
                    fmt(layout["estimated_cost_per_query"]),
                    fmt(layout["measured_combine_us_per_query"]),
                    fmt(layout["combine_calls_per_query"]),
                    fmt(layout["build_ms"]),
                    fmt(layout["update_avg_us"]),
                    fmt(layout["memory_units"], 0),
                    fmt(layout["node_count"], 0),
                    fmt(layout["height"], 0),
                ]
            )

    prefix = args.prefix
    write_markdown_table(
        TABLE_DIR / f"{prefix}main_results.md",
        [
            "Scenario",
            "Seeds",
            "Balanced avg us",
            "Learned avg us",
            "Learned speedup",
            "Best learned layout",
            "Best learned avg us",
            "Best learned speedup",
            "Iterative speedup",
            "Best layout",
            "Best avg us",
        ],
        main_rows,
    )
    write_markdown_table(
        TABLE_DIR / f"{prefix}layout_details.md",
        [
            "Scenario",
            "Layout",
            "Seeds",
            "Avg us",
            "P95 us",
            "P99 us",
            "Est. cost/q",
            "Measured combine us/q",
            "Combines/q",
            "Build ms",
            "Update us",
            "Memory units",
            "Node count",
            "Height",
        ],
        layout_rows,
    )
    write_markdown_table(
        TABLE_DIR / f"{prefix}learned_speedups.md",
        [
            "Scenario",
            "Best learned layout",
            "Speedup over balanced",
            "Balanced/iterative",
            "Est. cost/q",
            "Combines/q",
            "Build ms",
            "Update us",
            "Memory units",
            "Height",
        ],
        speedup_rows,
    )
    write_markdown_table(
        TABLE_DIR / f"{prefix}oracle_comparison.md",
        ["Scenario", "Oracle avg us", "Best learned layout", "Best learned avg us", "Best learned/oracle", "Balanced avg us", "Balanced/oracle"],
        oracle_rows,
    )

    correctness_total = len(correctness)
    correctness_passed = sum(1 for row in correctness if str(row.get("correct", "0")) == "1")
    write_markdown_table(
        TABLE_DIR / f"{prefix}correctness_summary.md",
        ["Results file", "Correctness rows", "Passed", "Failed"],
        [[args.results_file, str(correctness_total), str(correctness_passed), str(correctness_total - correctness_passed)]],
    )

    notes = [
        "# Generated Experiment Notes",
        "",
        f"Source CSV: `{results_path}`.",
        f"Correctness CSV: `{correctness_path}`.",
        "",
        "## Headline Findings",
        "",
        *claim_rows,
        "",
        "## Reproducibility Commands",
        "",
        f"`python3 python/run_experiments.py --preset canonical --seed 20260507 --results-file results.csv --correctness-file correctness.csv`",
        f"`python3 python/run_experiments.py --preset journal --seeds 20260507,20260608 --results-file journal_results.csv --correctness-file journal_correctness.csv`",
        f"`python3 python/analyze_results.py --results-file {args.results_file} --correctness-file {args.correctness_file} --prefix {prefix}`",
    ]
    (NOTES_DIR / f"{prefix}generated_results.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(f"Wrote {TABLE_DIR / f'{prefix}main_results.md'}")
    print(f"Wrote {TABLE_DIR / f'{prefix}layout_details.md'}")
    print(f"Wrote {NOTES_DIR / f'{prefix}generated_results.md'}")


if __name__ == "__main__":
    main()
