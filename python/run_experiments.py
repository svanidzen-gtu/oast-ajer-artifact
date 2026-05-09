#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from oast.benchmark import benchmark_queries_repeated, benchmark_updates, correctness_check
from oast.data_gen import generate_array, persist_array_metadata
from oast.layouts import (
    FenwickSum,
    IterativeSegmentTree,
    RangeSummaryCache,
    SegmentTree,
    SqrtDecomposition,
    ValidatedLayout,
    balanced_split,
    frequency_split,
    greedy_split,
    hybrid_split,
    learned_split,
)
from oast.learned_model import train_cost_model
from oast.monoids import (
    CompressedFunctionMonoid,
    FrequencyMapMonoid,
    Monoid,
    SparseMatrixMonoid,
    SumMonoid,
)
from oast.oracle import build_oracle_tree
from oast.workload import generate_queries, generate_updates, save_queries


def make_monoid(name: str) -> Monoid:
    if name == "sum":
        return SumMonoid()
    if name == "sparse_matrix":
        return SparseMatrixMonoid(k=18)
    if name == "function_composition":
        return CompressedFunctionMonoid(k=96)
    if name == "frequency_map":
        return FrequencyMapMonoid()
    raise ValueError(name)


def _scenario(
    monoid: str,
    distribution: str,
    train_workload: str,
    test_workload: str,
    n: int,
    train_q: int,
    test_q: int,
    updates: int,
    include_oracle: bool = False,
) -> Dict[str, Any]:
    return {
        "monoid": monoid,
        "distribution": distribution,
        "train_workload": train_workload,
        "test_workload": test_workload,
        "n": n,
        "train_q": train_q,
        "test_q": test_q,
        "updates": updates,
        "include_oracle": include_oracle,
    }


def _standard_scenarios(n: int, train_q: int, test_q: int, updates: int) -> List[Dict[str, Any]]:
    return [
        _scenario("sum", "uniform", "uniform", "uniform", n, train_q, test_q, updates),
        _scenario("sparse_matrix", "uniform", "uniform", "uniform", n, train_q, test_q, updates),
        _scenario("sparse_matrix", "hot_expensive", "hot", "hot", n, train_q, test_q, updates),
        _scenario("sparse_matrix", "hot_expensive", "hot", "shifted", n, train_q, test_q, updates),
        _scenario("sparse_matrix", "sparse_to_dense", "expensive_crossing", "expensive_crossing", n, train_q, test_q, updates),
        _scenario("function_composition", "hot_expensive", "hot", "hot", n, train_q, test_q, updates),
        _scenario(
            "function_composition",
            "compressible_to_incompressible",
            "expensive_crossing",
            "expensive_crossing",
            n,
            train_q,
            test_q,
            updates,
        ),
        _scenario("frequency_map", "hot_expensive", "hot", "hot", n, train_q, test_q, updates),
        _scenario("frequency_map", "alternating", "expensive_crossing", "expensive_crossing", n, train_q, test_q, updates),
    ]


def _representative_scenarios(n: int, train_q: int, test_q: int, updates: int) -> List[Dict[str, Any]]:
    return [
        _scenario("sum", "uniform", "uniform", "uniform", n, train_q, test_q, updates),
        _scenario("sparse_matrix", "hot_expensive", "hot", "hot", n, train_q, test_q, updates),
        _scenario("sparse_matrix", "hot_expensive", "hot", "shifted", n, train_q, test_q, updates),
        _scenario("function_composition", "hot_expensive", "hot", "hot", n, train_q, test_q, updates),
        _scenario("frequency_map", "hot_expensive", "hot", "hot", n, train_q, test_q, updates),
    ]


def experiment_grid(preset: str) -> List[Dict[str, Any]]:
    if preset == "smoke":
        n, train_q, test_q, updates = 72, 120, 180, 20
        return [
            _scenario("sum", "uniform", "uniform", "uniform", n, train_q, test_q, updates),
            _scenario("sparse_matrix", "hot_expensive", "hot", "hot", n, train_q, test_q, updates, include_oracle=True),
        ]
    if preset == "journal":
        return [
            *_representative_scenarios(96, 140, 220, 18),
            *_standard_scenarios(192, 240, 360, 28),
            *_representative_scenarios(288, 220, 320, 30),
            _scenario("sparse_matrix", "hot_expensive", "hot", "hot", 72, 180, 260, 30, include_oracle=True),
        ]
    if preset == "medium_full_builder":
        n, train_q, test_q, updates = 512, 240, 360, 28
        return [
            _scenario("sparse_matrix", "hot_expensive", "hot", "hot", n, train_q, test_q, updates),
            _scenario("function_composition", "hot_expensive", "hot", "hot", n, train_q, test_q, updates),
        ]
    n, train_q, test_q, updates = 192, 650, 900, 80
    return [
        *_standard_scenarios(n, train_q, test_q, updates),
        _scenario("sparse_matrix", "hot_expensive", "hot", "hot", 72, 180, 260, 30, include_oracle=True),
    ]


def build_layouts(
    monoid: Monoid,
    monoid_name: str,
    values: Sequence[Any],
    train_queries: Sequence[Tuple[int, int]],
    alpha: float,
    seed: int,
    include_oracle: bool,
) -> Tuple[List[Any], Dict[str, Any]]:
    leaf_summaries = [monoid.from_value(v) for v in values]
    model_summaries = list(leaf_summaries)
    summary_cache = RangeSummaryCache(monoid, leaf_summaries)
    summary_budget = 360
    stride = max(1, len(train_queries) // summary_budget)
    for ql, qr in train_queries[::stride][:summary_budget]:
        mid = (ql + qr) // 2
        model_summaries.append(summary_cache.get(ql, qr))
        if ql < qr:
            model_summaries.append(summary_cache.get(ql, mid))
            model_summaries.append(summary_cache.get(mid + 1, qr))
    model = train_cost_model(monoid, model_summaries, seed=seed + 71, use_measurements=False)
    runtime_model = train_cost_model(monoid, model_summaries, seed=seed + 73, use_measurements=True)
    # A small uniform prior keeps workload-aware layouts from overfitting a
    # narrow hot region while preserving the workload signal as the majority.
    robust_prior = generate_queries(len(values), max(32, len(train_queries) // 8), "uniform", seed + 1337)
    layout_queries = list(train_queries) + robust_prior
    train_validation = list(train_queries[:: max(1, len(train_queries) // 180)])
    short_validation = generate_queries(len(values), max(32, len(train_queries) // 10), "short", seed + 1441)
    long_validation = generate_queries(len(values), max(32, len(train_queries) // 10), "long", seed + 1447)
    shifted_validation = generate_queries(len(values), max(32, len(train_queries) // 10), "shifted", seed + 1451)
    validation_queries = train_validation + robust_prior + short_validation + long_validation + shifted_validation

    def make_portfolio_candidates(seed_base: int) -> List[Any]:
        return [
            SegmentTree("portfolio_balanced", monoid, values, balanced_split, layout_queries, alpha=0.25, seed=seed + seed_base),
            SegmentTree("portfolio_greedy_a20", monoid, values, greedy_split, layout_queries, alpha=0.20, seed=seed + seed_base + 1),
            SegmentTree("portfolio_greedy_a25", monoid, values, greedy_split, layout_queries, alpha=0.25, seed=seed + seed_base + 2),
            SegmentTree("portfolio_greedy_a33", monoid, values, greedy_split, layout_queries, alpha=0.33, seed=seed + seed_base + 3),
            SegmentTree("portfolio_learned_a20", monoid, values, learned_split, layout_queries, alpha=0.20, learned_model=model, seed=seed + seed_base + 4),
            SegmentTree("portfolio_learned_a25", monoid, values, learned_split, layout_queries, alpha=0.25, learned_model=model, seed=seed + seed_base + 5),
            SegmentTree("portfolio_learned_a33", monoid, values, learned_split, layout_queries, alpha=0.33, learned_model=model, seed=seed + seed_base + 6),
            SegmentTree("portfolio_runtime_a25", monoid, values, learned_split, layout_queries, alpha=0.25, learned_model=runtime_model, seed=seed + seed_base + 7),
        ]
    layouts: List[Any] = [
        SegmentTree("balanced", monoid, values, balanced_split, layout_queries, alpha=alpha, seed=seed),
        IterativeSegmentTree(monoid, values),
        SqrtDecomposition(monoid, values),
        SegmentTree("frequency", monoid, values, frequency_split, layout_queries, alpha=alpha, seed=seed + 1),
        SegmentTree("hybrid", monoid, values, hybrid_split, layout_queries, alpha=alpha, seed=seed + 2),
        SegmentTree("operator_greedy", monoid, values, greedy_split, layout_queries, alpha=alpha, seed=seed + 3),
        SegmentTree("learned", monoid, values, learned_split, layout_queries, alpha=alpha, learned_model=model, seed=seed + 4),
        SegmentTree("learned_runtime", monoid, values, learned_split, layout_queries, alpha=alpha, learned_model=runtime_model, seed=seed + 6),
        ValidatedLayout("learned_portfolio", make_portfolio_candidates(20), validation_queries),
    ]
    if monoid_name == "sum":
        layouts.append(FenwickSum(values))
    if include_oracle:
        layouts.append(build_oracle_tree(monoid, values, layout_queries[:220], alpha=alpha, seed=seed + 5))
    return layouts, {"estimated": model.to_dict(), "runtime": runtime_model.to_dict()}


def row_from_metrics(config: Dict[str, Any], layout: Any, qmetrics: Any, umetrics: Any, seed: int, correct: bool) -> Dict[str, Any]:
    return {
        "seed": seed,
        "monoid": config["monoid"],
        "distribution": config["distribution"],
        "train_workload": config["train_workload"],
        "test_workload": config["test_workload"],
        "n": config["n"],
        "train_q": config["train_q"],
        "test_q": config["test_q"],
        "updates": config["updates"],
        "timing_repeats": config.get("timing_repeats", 1),
        "warmup_runs": config.get("warmup_runs", 1),
        "layout": layout.name,
        "correct": int(correct),
        "build_ms": layout.build_ns / 1e6,
        "query_total_ms": qmetrics.total_ns / 1e6,
        "avg_query_us": qmetrics.avg_us,
        "p50_query_us": qmetrics.p50_us,
        "p95_query_us": qmetrics.p95_us,
        "p99_query_us": qmetrics.p99_us,
        "combine_calls_per_query": qmetrics.combine_calls / max(1, config["test_q"]),
        "estimated_cost_per_query": qmetrics.estimated_cost / max(1, config["test_q"]),
        "measured_combine_us_per_query": (qmetrics.measured_combine_ns / 1000.0) / max(1, config["test_q"]),
        "bytes_touched_per_query": qmetrics.bytes_touched / max(1, config["test_q"]),
        "update_avg_us": umetrics.avg_us,
        "update_combine_calls": umetrics.combine_calls / max(1, config["updates"]),
        "update_estimated_cost": umetrics.estimated_cost / max(1, config["updates"]),
        "memory_units": layout.memory_units(),
        "node_count": layout.node_count(),
        "height": layout.height(),
        "selected_layout": getattr(layout, "selected_name", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["smoke", "canonical", "journal", "medium_full_builder"], default="canonical")
    parser.add_argument("--seed", type=int, default=20260507)
    parser.add_argument(
        "--seeds",
        default="",
        help="Comma-separated seed list. If omitted, --seed is used.",
    )
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--results-file", default="results.csv")
    parser.add_argument("--correctness-file", default="correctness.csv")
    parser.add_argument("--timing-repeats", type=int, default=1)
    parser.add_argument("--warmup-runs", type=int, default=1)
    args = parser.parse_args()

    result_dir = ROOT / "data" / "results"
    arrays_dir = ROOT / "data" / "arrays"
    workloads_dir = ROOT / "data" / "workloads"
    result_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    correctness_rows: List[Dict[str, Any]] = []
    models: Dict[str, Any] = {}

    base_seeds = [args.seed] if not args.seeds.strip() else [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    configs = experiment_grid(args.preset)
    total = len(configs) * len(base_seeds)
    run_idx = 0
    for seed_offset, base_seed in enumerate(base_seeds):
        for idx, config in enumerate(configs):
            run_idx += 1
            seed = base_seed + idx * 1009
            monoid = make_monoid(config["monoid"])
            print(
                f"[{run_idx}/{total}] seed={seed} {config['monoid']} {config['distribution']} "
                f"train={config['train_workload']} test={config['test_workload']} n={config['n']}",
                flush=True,
            )
            values = generate_array(config["monoid"], config["distribution"], config["n"], seed)
            config = {**config, "timing_repeats": args.timing_repeats, "warmup_runs": args.warmup_runs}
            train_queries = generate_queries(config["n"], config["train_q"], config["train_workload"], seed + 11)
            test_queries = generate_queries(config["n"], config["test_q"], config["test_workload"], seed + 23)
            updates = generate_updates(config["n"], config["updates"], "hot" if config["train_workload"] == "hot" else "uniform", seed + 37)
            slug = (
                f"{idx:02d}_seed{seed}_{config['monoid']}_{config['distribution']}_"
                f"{config['train_workload']}_{config['test_workload']}_n{config['n']}"
            )
            persist_array_metadata(arrays_dir / f"{slug}.json", config["monoid"], config["distribution"], config["n"], seed)
            save_queries(workloads_dir / f"{slug}_train.csv", train_queries)
            save_queries(workloads_dir / f"{slug}_test.csv", test_queries)

            include_oracle = bool(config.get("include_oracle", False))
            layouts, model = build_layouts(monoid, config["monoid"], values, train_queries, args.alpha, seed, include_oracle)
            models[slug] = model
            correct, message = correctness_check(monoid, values, layouts, test_queries, max_checks=60)
            correctness_rows.append({**config, "seed": seed, "correct": int(correct), "message": message})
            if not correct:
                raise AssertionError(message)
            for layout in layouts:
                qmetrics = benchmark_queries_repeated(
                    layout,
                    test_queries,
                    warmup_runs=args.warmup_runs,
                    repeats=args.timing_repeats,
                )
                umetrics = benchmark_updates(layout, config["monoid"], config["distribution"], config["n"], updates, seed)
                rows.append(row_from_metrics(config, layout, qmetrics, umetrics, seed, correct))

    results_path = result_dir / args.results_file
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    correctness_path = result_dir / args.correctness_file
    with correctness_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(correctness_rows[0].keys()))
        writer.writeheader()
        writer.writerows(correctness_rows)

    model_name = Path(args.results_file).with_suffix(".models.json").name
    (result_dir / model_name).write_text(json.dumps(models, indent=2), encoding="utf-8")
    print(f"Wrote {results_path}")
    print(f"Wrote {correctness_path}")


if __name__ == "__main__":
    main()
