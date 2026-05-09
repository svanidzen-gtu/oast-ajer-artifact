#!/usr/bin/env python3
from __future__ import annotations

import csv
import html
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results" / "results.csv"
FIG_DIR = ROOT / "outputs" / "figures"

PALETTE = {
    "balanced": "#355C7D",
    "iterative": "#6C5B7B",
    "sqrt": "#C06C84",
    "frequency": "#F67280",
    "hybrid": "#2A9D8F",
    "operator_greedy": "#E9C46A",
    "learned": "#E76F51",
    "fenwick": "#4D908E",
    "oracle_dp": "#264653",
}


def read_rows() -> List[Dict[str, Any]]:
    with RESULTS.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row: Dict[str, Any], key: str) -> float:
    return float(row[key])


def scenario_key(row: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
    return (row["monoid"], row["distribution"], row["train_workload"], row["test_workload"], row["n"])


def slug(key: Tuple[str, str, str, str, str]) -> str:
    return "_".join(part.replace("/", "_").replace(" ", "_") for part in key)


def label(key: Tuple[str, str, str, str, str]) -> str:
    monoid, dist, train, test, n = key
    if train == test:
        return f"{monoid} / {dist} / {test} / n={n}"
    return f"{monoid} / {dist} / {train} to {test} / n={n}"


def bar_chart(path: Path, title: str, rows: List[Dict[str, Any]], metric: str, unit: str) -> None:
    rows = sorted(rows, key=lambda row: f(row, metric))
    width = 980
    row_h = 34
    left = 190
    right = 40
    top = 64
    height = top + row_h * len(rows) + 44
    max_value = max(f(row, metric) for row in rows) or 1.0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfbf8"/>',
        f'<text x="{left}" y="32" font-family="Arial, sans-serif" font-size="20" font-weight="700" fill="#222">{html.escape(title)}</text>',
        f'<text x="{left}" y="52" font-family="Arial, sans-serif" font-size="12" fill="#555">Metric: {html.escape(metric)} ({html.escape(unit)})</text>',
    ]
    chart_w = width - left - right
    for i, row in enumerate(rows):
        y = top + i * row_h
        value = f(row, metric)
        bar_w = max(1, int(chart_w * value / max_value))
        color = PALETTE.get(row["layout"], "#777")
        lines.extend(
            [
                f'<text x="16" y="{y + 20}" font-family="Arial, sans-serif" font-size="13" fill="#222">{html.escape(row["layout"])}</text>',
                f'<rect x="{left}" y="{y}" width="{bar_w}" height="22" fill="{color}" rx="3"/>',
                f'<text x="{left + bar_w + 8}" y="{y + 16}" font-family="Arial, sans-serif" font-size="12" fill="#222">{value:.2f}</text>',
            ]
        )
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def speedup_chart(path: Path, rows: List[Dict[str, Any]]) -> None:
    scenarios = defaultdict(dict)
    for row in rows:
        scenarios[scenario_key(row)][row["layout"]] = row
    items = []
    for key, by_layout in scenarios.items():
        if "balanced" in by_layout and "learned" in by_layout:
            speedup = f(by_layout["balanced"], "avg_query_us") / max(1e-9, f(by_layout["learned"], "avg_query_us"))
            items.append((label(key), speedup))
    items.sort(key=lambda x: x[1], reverse=True)
    width = 1120
    row_h = 36
    left = 420
    top = 54
    height = top + row_h * len(items) + 48
    max_value = max([x[1] for x in items] + [1.0])
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfbf8"/>',
        f'<text x="{left}" y="30" font-family="Arial, sans-serif" font-size="20" font-weight="700" fill="#222">Learned layout speedup over balanced</text>',
        f'<line x1="{left + int((width-left-60)/max_value)}" x2="{left + int((width-left-60)/max_value)}" y1="{top-10}" y2="{height-28}" stroke="#888" stroke-dasharray="4 4"/>',
    ]
    for i, (name, speedup) in enumerate(items):
        y = top + i * row_h
        bar_w = max(1, int((width - left - 60) * speedup / max_value))
        color = "#2A9D8F" if speedup >= 1.0 else "#C06C84"
        lines.extend(
            [
                f'<text x="16" y="{y + 18}" font-family="Arial, sans-serif" font-size="12" fill="#222">{html.escape(name)}</text>',
                f'<rect x="{left}" y="{y}" width="{bar_w}" height="23" fill="{color}" rx="3"/>',
                f'<text x="{left + bar_w + 8}" y="{y + 17}" font-family="Arial, sans-serif" font-size="12" fill="#222">{speedup:.2f}x</text>',
            ]
        )
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = read_rows()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for pattern in ("avg_query_*.svg", "estimated_cost_*.svg", "learned_speedups.svg"):
        for old in FIG_DIR.glob(pattern):
            old.unlink()
    by_scenario: Dict[Tuple[str, str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scenario[scenario_key(row)].append(row)
    for key, group in by_scenario.items():
        bar_chart(FIG_DIR / f"avg_query_{slug(key)}.svg", label(key), group, "avg_query_us", "microseconds")
        bar_chart(FIG_DIR / f"estimated_cost_{slug(key)}.svg", label(key), group, "estimated_cost_per_query", "operator units")
    speedup_chart(FIG_DIR / "learned_speedups.svg", rows)
    print(f"Wrote SVG figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
