#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data" / "results"
TABLE_DIR = ROOT / "outputs" / "tables"


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scenario_key(row: Dict[str, str]) -> Tuple[str, str, str, str, str]:
    return (row["monoid"], row["distribution"], row["train_workload"], row["test_workload"], row["n"])


def scenario_label(key: Tuple[str, str, str, str, str]) -> str:
    monoid, dist, train, test, n = key
    if train == test:
        return f"{monoid}/{dist}/{test}/n={n}"
    return f"{monoid}/{dist}/{train}->{test}/n={n}"


def is_learned_family(layout: str) -> bool:
    return layout == "learned" or layout.startswith("learned_") or layout.startswith("oast_")


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def wilcoxon_signed_rank(diffs: Sequence[float]) -> float:
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return 1.0
    abs_with_sign = sorted((abs(d), 1 if d > 0 else -1) for d in nonzero)
    ranks: List[Tuple[float, int]] = []
    i = 0
    while i < n:
        j = i
        while j < n and abs(abs_with_sign[j][0] - abs_with_sign[i][0]) <= 1e-12:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks.append((avg_rank, abs_with_sign[k][1]))
        i = j
    w_plus = sum(rank for rank, sign in ranks if sign > 0)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    if var_w <= 0:
        return 1.0
    z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
    return max(0.0, min(1.0, 2.0 * (1.0 - normal_cdf(abs(z)))))


def bootstrap_median_ci(values: Sequence[float], reps: int, seed: int) -> Tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    rnd = random.Random(seed)
    medians = []
    for _ in range(reps):
        sample = [values[rnd.randrange(len(values))] for _ in values]
        medians.append(statistics.median(sample))
    medians.sort()
    lo = medians[int(0.025 * (len(medians) - 1))]
    hi = medians[int(0.975 * (len(medians) - 1))]
    return lo, hi


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    m = len(p_values)
    for rank, (idx, p) in enumerate(indexed):
        value = min(1.0, (m - rank) * p)
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def write_markdown(path: Path, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-file", default="journal_results.csv")
    parser.add_argument("--out-prefix", default="journal_")
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260507)
    args = parser.parse_args()

    rows = read_rows(RESULT_DIR / args.results_file)
    by_scenario_seed_layout: Dict[Tuple[Tuple[str, str, str, str, str], str, str], Dict[str, str]] = {}
    by_scenario: Dict[Tuple[str, str, str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = scenario_key(row)
        by_scenario[key].append(row)
        by_scenario_seed_layout[(key, row["seed"], row["layout"])] = row

    result_rows: List[Dict[str, str]] = []
    p_values: List[float] = []
    for key, group in sorted(by_scenario.items()):
        layout_means: Dict[str, float] = defaultdict(float)
        layout_counts: Dict[str, int] = defaultdict(int)
        for row in group:
            layout_means[row["layout"]] += float(row["avg_query_us"])
            layout_counts[row["layout"]] += 1
        for layout in list(layout_means):
            layout_means[layout] /= max(1, layout_counts[layout])
        learned_layouts = [layout for layout in layout_means if is_learned_family(layout)]
        if not learned_layouts:
            continue
        best_learned = min(learned_layouts, key=lambda layout: layout_means[layout])
        comparisons = [("best_learned", best_learned), ("learned", "learned"), ("learned_runtime", "learned_runtime"), ("learned_portfolio", "learned_portfolio")]
        for comparison_name, layout in comparisons:
            for baseline in ("balanced", "iterative"):
                seeds = sorted({row["seed"] for row in group})
                speedups: List[float] = []
                diffs: List[float] = []
                used = 0
                for seed in seeds:
                    b = by_scenario_seed_layout.get((key, seed, baseline))
                    l = by_scenario_seed_layout.get((key, seed, layout))
                    if not b or not l:
                        continue
                    b_us = float(b["avg_query_us"])
                    l_us = float(l["avg_query_us"])
                    speedups.append(b_us / max(1e-9, l_us))
                    diffs.append(b_us - l_us)
                    used += 1
                if used == 0:
                    continue
                ci_lo, ci_hi = bootstrap_median_ci(speedups, args.bootstrap_reps, args.seed + len(result_rows))
                p = wilcoxon_signed_rank(diffs)
                p_values.append(p)
                result_rows.append(
                    {
                        "scenario": scenario_label(key),
                        "comparison": comparison_name,
                        "layout": layout,
                        "baseline": baseline,
                        "pairs": str(used),
                        "median_speedup": f"{statistics.median(speedups):.3f}",
                        "ci95_low": f"{ci_lo:.3f}",
                        "ci95_high": f"{ci_hi:.3f}",
                        "wilcoxon_p": f"{p:.6f}",
                        "holm_p": "",
                    }
                )

    adjusted = holm_adjust(p_values)
    for row, p in zip(result_rows, adjusted):
        row["holm_p"] = f"{p:.6f}"

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLE_DIR / f"{args.out_prefix}paired_statistics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result_rows[0].keys()))
        writer.writeheader()
        writer.writerows(result_rows)
    md_path = TABLE_DIR / f"{args.out_prefix}paired_statistics.md"
    write_markdown(md_path, list(result_rows[0].keys()), [[row[h] for h in result_rows[0].keys()] for row in result_rows])
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
