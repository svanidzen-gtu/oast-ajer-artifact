#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data" / "results"
TABLE_DIR = ROOT / "outputs" / "tables"


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row: Dict[str, str]) -> Tuple[str, str, str, str, str, str]:
    return (row["monoid"], row["distribution"], row["train_workload"], row["test_workload"], row["n"], row["seed"])


def scenario(row: Dict[str, str]) -> str:
    train, test = row["train_workload"], row["test_workload"]
    workload = test if train == test else f"{train}->{test}"
    return f"{row['monoid']}/{row['distribution']}/{workload}/n={row['n']}"


def break_even(build_ms: float, baseline_us: float, learned_us: float) -> str:
    delta = baseline_us - learned_us
    if delta <= 0:
        return "no break-even"
    return f"{(build_ms * 1000.0 / delta):.0f}"


def write_markdown(path: Path, headers: List[str], rows: List[List[str]]) -> None:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-file", default="journal_results.csv")
    parser.add_argument("--out-prefix", default="journal_")
    args = parser.parse_args()

    rows = read_rows(RESULT_DIR / args.results_file)
    grouped: Dict[Tuple[str, str, str, str, str, str], Dict[str, Dict[str, str]]] = defaultdict(dict)
    for row in rows:
        grouped[key(row)][row["layout"]] = row

    out_rows: List[List[str]] = []
    for _, layouts in sorted(grouped.items()):
        balanced = layouts.get("balanced")
        iterative = layouts.get("iterative")
        if not balanced or not iterative:
            continue
        for layout_name in ("learned_runtime", "learned_portfolio"):
            learned = layouts.get(layout_name)
            if not learned:
                continue
            out_rows.append(
                [
                    scenario(learned),
                    learned["seed"],
                    layout_name,
                    f"{float(learned['build_ms']):.2f}",
                    f"{float(balanced['avg_query_us']):.2f}",
                    f"{float(iterative['avg_query_us']):.2f}",
                    f"{float(learned['avg_query_us']):.2f}",
                    break_even(float(learned["build_ms"]), float(balanced["avg_query_us"]), float(learned["avg_query_us"])),
                    break_even(float(learned["build_ms"]), float(iterative["avg_query_us"]), float(learned["avg_query_us"])),
                ]
            )

    headers = [
        "Scenario",
        "Seed",
        "Layout",
        "Build ms",
        "Balanced us",
        "Iterative us",
        "Learned us",
        "Break-even vs balanced queries",
        "Break-even vs iterative queries",
    ]
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLE_DIR / f"{args.out_prefix}amortization.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(out_rows)
    md_path = TABLE_DIR / f"{args.out_prefix}amortization.md"
    write_markdown(md_path, headers, out_rows)
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
