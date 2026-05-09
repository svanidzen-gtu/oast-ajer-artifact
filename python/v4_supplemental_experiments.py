#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from oast.benchmark import benchmark_queries_repeated, benchmark_updates, correctness_check
from oast.data_gen import generate_array, hot_region
from oast.layouts import FenwickSum, IterativeSegmentTree, Node
from oast.monoids import CombineStats, CompressedFunctionMonoid, FrequencyMapMonoid, Monoid, SparseMatrixMonoid, SumMonoid
from oast.workload import Query, generate_queries, generate_updates, query_heat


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


def prefix(values: Sequence[float]) -> List[float]:
    out = [0.0]
    for value in values:
        out.append(out[-1] + value)
    return out


def range_sum(pref: Sequence[float], l: int, r: int) -> float:
    return pref[r + 1] - pref[l]


@dataclass
class FastContext:
    n: int
    train_queries: Sequence[Query]
    alpha: float
    heat: Sequence[float]
    heat_prefix: Sequence[float]
    size_prefix: Sequence[float]
    rng: random.Random
    use_future: bool = True
    use_balance: bool = True

    def bounds(self, l: int, r: int) -> Tuple[int, int]:
        length = r - l + 1
        min_left = max(1, int(self.alpha * length + 0.999999))
        max_left = min(length - 1, int((1.0 - self.alpha) * length))
        if min_left > max_left:
            mid_left = max(1, min(length - 1, length // 2))
            min_left = max_left = mid_left
        return l + min_left - 1, l + max_left - 1

    def clamp(self, l: int, r: int, split: int) -> int:
        lo, hi = self.bounds(l, r)
        return min(max(split, lo), hi)


SplitPolicy = Callable[[int, int, FastContext], int]


def weighted_split(l: int, r: int, ctx: FastContext, weights: Sequence[float]) -> int:
    lo, hi = ctx.bounds(l, r)
    total = sum(weights[l : r + 1])
    if total <= 0:
        return ctx.clamp(l, r, (l + r) // 2)
    running = 0.0
    for s in range(l, r):
        running += weights[s]
        if running >= total / 2:
            return ctx.clamp(l, r, s)
    return hi


def split_balanced(l: int, r: int, ctx: FastContext) -> int:
    return ctx.clamp(l, r, (l + r) // 2)


def split_heat(l: int, r: int, ctx: FastContext) -> int:
    return weighted_split(l, r, ctx, ctx.heat)


def split_complexity(l: int, r: int, ctx: FastContext) -> int:
    sizes = [ctx.size_prefix[i + 1] - ctx.size_prefix[i] for i in range(ctx.n)]
    return weighted_split(l, r, ctx, sizes)


def candidate_splits(l: int, r: int, ctx: FastContext, mode: str) -> List[int]:
    lo, hi = ctx.bounds(l, r)
    length = r - l + 1
    candidates: set[int] = set()
    if mode in {"midpoint", "all"}:
        candidates.add(split_balanced(l, r, ctx))
    if mode in {"quantiles", "all"}:
        for q in (0.25, 0.30, 0.33, 0.40, 0.50, 0.60, 0.67, 0.70, 0.75):
            candidates.add(ctx.clamp(l, r, l + int(length * q) - 1))
    if mode in {"workload", "all"}:
        for ql, qr in ctx.train_queries:
            if l <= ql - 1 <= r - 1:
                candidates.add(ctx.clamp(l, r, ql - 1))
            if l <= qr <= r - 1:
                candidates.add(ctx.clamp(l, r, qr))
    if mode in {"heat", "all"}:
        candidates.add(split_heat(l, r, ctx))
    if mode in {"complexity", "all"}:
        changes: List[Tuple[float, int]] = []
        for s in range(l, r):
            a = range_sum(ctx.size_prefix, s, s)
            b = range_sum(ctx.size_prefix, s + 1, s + 1)
            h = ctx.heat[s] + ctx.heat[s + 1]
            changes.append((abs(a - b) * (1.0 + h / max(1, len(ctx.train_queries))), s))
        for _, s in sorted(changes, reverse=True)[:6]:
            candidates.add(ctx.clamp(l, r, s))
    if mode in {"random", "all"} and length > 32:
        for _ in range(8):
            candidates.add(ctx.rng.randint(lo, hi))
    if not candidates:
        candidates.add(split_balanced(l, r, ctx))
    return sorted(s for s in candidates if lo <= s <= hi)


def score_split(l: int, r: int, split: int, ctx: FastContext) -> float:
    relevant = [q for q in ctx.train_queries if not (q[1] < l or q[0] > r)]
    if len(relevant) > 160:
        stride = max(1, len(relevant) // 160)
        relevant = relevant[::stride][:160]
    if not relevant:
        return 0.0
    score = 0.0
    for ql, qr in relevant:
        a, b = max(l, ql), min(r, qr)
        if a > b:
            continue
        if a <= split < b and not (a == l and b == r):
            left_size = max(1.0, range_sum(ctx.size_prefix, a, split) / max(1, split - a + 1))
            right_size = max(1.0, range_sum(ctx.size_prefix, split + 1, b) / max(1, b - split))
            score += left_size * right_size
        elif ctx.use_future:
            child_len = (split - l + 1) if b <= split else (r - split)
            local_size = max(1.0, range_sum(ctx.size_prefix, a, b) / max(1, b - a + 1))
            score += 0.025 * local_size * max(1, child_len.bit_length())
    if ctx.use_balance:
        length = r - l + 1
        imbalance = abs((split - l + 1) - (r - split)) / length
        score += 0.15 * len(relevant) * imbalance
    return score / max(1, len(relevant))


def make_scored_split(mode: str, use_future: bool = True, use_balance: bool = True) -> SplitPolicy:
    def policy(l: int, r: int, ctx: FastContext) -> int:
        ctx.use_future = use_future
        ctx.use_balance = use_balance
        candidates = candidate_splits(l, r, ctx, mode)
        return min(candidates, key=lambda s: score_split(l, r, s, ctx))

    return policy


class FastSegmentTree:
    def __init__(
        self,
        name: str,
        monoid: Monoid,
        values: Sequence[Any],
        train_queries: Sequence[Query],
        split_policy: SplitPolicy,
        alpha: float,
        seed: int,
    ):
        self.name = name
        self.monoid = monoid
        self.values = list(values)
        self.leaf_summaries = [monoid.from_value(v) for v in values]
        sizes = [max(1, monoid.summary_size(s)) for s in self.leaf_summaries]
        self.ctx = FastContext(
            n=len(values),
            train_queries=train_queries,
            alpha=alpha,
            heat=query_heat(len(values), train_queries),
            heat_prefix=prefix(query_heat(len(values), train_queries)),
            size_prefix=prefix(sizes),
            rng=random.Random(seed),
        )
        self.build_stats = CombineStats()
        start = perf_counter_ns()
        self.root = self._build(0, len(values) - 1, split_policy)
        self.build_ns = perf_counter_ns() - start

    def _build(self, l: int, r: int, split_policy: SplitPolicy) -> Node:
        if l == r:
            return Node(l, r, self.leaf_summaries[l])
        split = split_policy(l, r, self.ctx)
        left = self._build(l, split, split_policy)
        right = self._build(split + 1, r, split_policy)
        summary = self.monoid.combine(left.summary, right.summary, self.build_stats)
        node = Node(l, r, summary)
        node.split = split
        node.left = left
        node.right = right
        node.height = 1 + max(left.height, right.height)
        return node

    def query(self, l: int, r: int, stats: Optional[CombineStats] = None) -> Any:
        return self._query(self.root, l, r, stats)

    def _query(self, node: Node, l: int, r: int, stats: Optional[CombineStats]) -> Any:
        if l <= node.l and node.r <= r:
            return node.summary
        assert node.left is not None and node.right is not None and node.split is not None
        if r <= node.split:
            return self._query(node.left, l, r, stats)
        if l > node.split:
            return self._query(node.right, l, r, stats)
        left = self._query(node.left, l, node.split, stats)
        right = self._query(node.right, node.split + 1, r, stats)
        return self.monoid.combine(left, right, stats)

    def update(self, index: int, value: Any, stats: Optional[CombineStats] = None) -> None:
        self.values[index] = value
        self.leaf_summaries[index] = self.monoid.from_value(value)
        self._update(self.root, index, self.leaf_summaries[index], stats)

    def _update(self, node: Node, index: int, summary: Any, stats: Optional[CombineStats]) -> None:
        if node.l == node.r:
            node.summary = summary
            return
        assert node.left is not None and node.right is not None and node.split is not None
        if index <= node.split:
            self._update(node.left, index, summary, stats)
        else:
            self._update(node.right, index, summary, stats)
        node.summary = self.monoid.combine(node.left.summary, node.right.summary, stats)

    def memory_units(self) -> int:
        total = 0
        stack = [self.root]
        while stack:
            node = stack.pop()
            total += self.monoid.summary_size(node.summary)
            if node.left is not None:
                stack.append(node.left)
            if node.right is not None:
                stack.append(node.right)
        return total

    def node_count(self) -> int:
        return 2 * len(self.values) - 1

    def height(self) -> int:
        return self.root.height


class FastPortfolio:
    def __init__(self, name: str, candidates: Sequence[Any], validation_queries: Sequence[Query]):
        self.name = name
        self.candidates = list(candidates)
        start = perf_counter_ns()
        self.selected = min(self.candidates, key=lambda ds: benchmark_queries_repeated(ds, validation_queries, 1, 2).avg_us)
        self.build_ns = sum(getattr(ds, "build_ns", 0) for ds in candidates) + (perf_counter_ns() - start)
        self.selected_name = self.selected.name

    def query(self, l: int, r: int, stats: Optional[CombineStats] = None) -> Any:
        return self.selected.query(l, r, stats)

    def update(self, index: int, value: Any, stats: Optional[CombineStats] = None) -> None:
        self.selected.update(index, value, stats)

    def memory_units(self) -> int:
        return self.selected.memory_units()

    def node_count(self) -> int:
        return self.selected.node_count()

    def height(self) -> int:
        return self.selected.height()


def trace_inspired_queries(n: int, count: int, seed: int) -> List[Query]:
    rnd = random.Random(seed)
    dashboards = []
    for frac in (0.10, 0.25, 0.50, 0.75):
        center = int(frac * (n - 1))
        for width in (max(2, n // 64), max(4, n // 16), max(8, n // 8)):
            dashboards.append((max(0, center - width // 2), min(n - 1, center + width // 2)))
    queries: List[Query] = []
    cursor = rnd.randrange(n)
    for i in range(count):
        mode = rnd.random()
        if mode < 0.50:
            queries.append(dashboards[rnd.randrange(len(dashboards))])
        elif mode < 0.80:
            width = rnd.randint(max(2, n // 64), max(4, n // 10))
            cursor = min(n - 1, max(0, cursor + rnd.randint(-max(2, n // 32), max(2, n // 32))))
            queries.append((max(0, cursor - width // 2), min(n - 1, cursor + width // 2)))
        else:
            a, b = rnd.randrange(n), rnd.randrange(n)
            queries.append((min(a, b), max(a, b)))
    return queries


def shifted_queries(n: int, count: int, kind: str, seed: int) -> List[Query]:
    if kind in {"uniform", "hot", "shifted", "short", "long", "expensive_crossing"}:
        return generate_queries(n, count, kind, seed)
    if kind == "trace":
        return trace_inspired_queries(n, count, seed)
    if kind == "hot_near":
        base = generate_queries(n, count, "hot", seed)
        delta = max(4, n // 8)
        return [(min(n - 1, l + delta), min(n - 1, r + delta)) for l, r in base]
    if kind == "hot_far":
        base = generate_queries(n, count, "hot", seed)
        h0, _ = hot_region(n)
        target = 0 if h0 > n // 3 else (2 * n) // 3
        return [(min(n - 1, target + (r - l) // 2), min(n - 1, target + (r - l))) for l, r in base]
    if kind == "sparse_region":
        rnd = random.Random(seed)
        hi = max(1, n // 4)
        return [(min(a, b), max(a, b)) for a, b in ((rnd.randrange(hi), rnd.randrange(hi)) for _ in range(count))]
    if kind == "dense_region":
        rnd = random.Random(seed)
        lo = max(0, (3 * n) // 4)
        return [(min(a, b), max(a, b)) for a, b in ((rnd.randrange(lo, n), rnd.randrange(lo, n)) for _ in range(count))]
    raise ValueError(kind)


def configs(profile: str) -> List[Dict[str, Any]]:
    if profile == "key":
        return [
            {"monoid": "sum", "distribution": "uniform", "train": "uniform", "test": "uniform", "n": 192},
            {"monoid": "sparse_matrix", "distribution": "uniform", "train": "uniform", "test": "uniform", "n": 192},
            {"monoid": "sparse_matrix", "distribution": "hot_expensive", "train": "hot", "test": "hot", "n": 192},
            {"monoid": "sparse_matrix", "distribution": "hot_expensive", "train": "hot", "test": "shifted", "n": 192},
            {"monoid": "function_composition", "distribution": "hot_expensive", "train": "hot", "test": "hot", "n": 192},
            {"monoid": "frequency_map", "distribution": "hot_expensive", "train": "hot", "test": "hot", "n": 192},
            {"monoid": "frequency_map", "distribution": "block_structured", "train": "trace", "test": "trace", "n": 192},
        ]
    if profile == "large":
        out: List[Dict[str, Any]] = []
        for n in (512, 1024):
            out.extend(
                [
                    {"monoid": "sparse_matrix", "distribution": "hot_expensive", "train": "hot", "test": "hot", "n": n},
                    {"monoid": "function_composition", "distribution": "hot_expensive", "train": "hot", "test": "hot", "n": n},
                    {"monoid": "frequency_map", "distribution": "block_structured", "train": "trace", "test": "trace", "n": n},
                ]
            )
        return out
    if profile == "shift":
        return [
            {"monoid": "sparse_matrix", "distribution": "hot_expensive", "train": "hot", "test": test, "n": 192}
            for test in ("hot", "hot_near", "hot_far", "uniform", "shifted")
        ] + [
            {"monoid": "sparse_matrix", "distribution": "hot_expensive", "train": "uniform", "test": "hot", "n": 192},
            {"monoid": "sparse_matrix", "distribution": "sparse_to_dense", "train": "sparse_region", "test": "dense_region", "n": 192},
            {"monoid": "function_composition", "distribution": "hot_expensive", "train": "short", "test": "long", "n": 192},
            {"monoid": "frequency_map", "distribution": "block_structured", "train": "uniform", "test": "trace", "n": 192},
        ]
    if profile == "alpha":
        return [
            {"monoid": "sparse_matrix", "distribution": "hot_expensive", "train": "hot", "test": "hot", "n": 192},
            {"monoid": "sparse_matrix", "distribution": "hot_expensive", "train": "hot", "test": "shifted", "n": 192},
            {"monoid": "function_composition", "distribution": "hot_expensive", "train": "hot", "test": "hot", "n": 192},
            {"monoid": "frequency_map", "distribution": "block_structured", "train": "trace", "test": "trace", "n": 192},
        ]
    raise ValueError(profile)


def build_portfolio_candidates(
    monoid: Monoid,
    values: Sequence[Any],
    train: Sequence[Query],
    seed: int,
) -> List[Any]:
    return [
        FastSegmentTree("portfolio_balanced", monoid, values, train, split_balanced, 0.25, seed + 200),
        FastSegmentTree("portfolio_a10", monoid, values, train, make_scored_split("all"), 0.10, seed + 201),
        FastSegmentTree("portfolio_a20", monoid, values, train, make_scored_split("all"), 0.20, seed + 202),
        FastSegmentTree("portfolio_a25", monoid, values, train, make_scored_split("all"), 0.25, seed + 203),
        FastSegmentTree("portfolio_a33", monoid, values, train, make_scored_split("all"), 0.33, seed + 204),
        FastSegmentTree("portfolio_a40", monoid, values, train, make_scored_split("all"), 0.40, seed + 205),
        IterativeSegmentTree(monoid, values),
    ]


def build_layouts(
    monoid: Monoid,
    monoid_name: str,
    values: Sequence[Any],
    train: Sequence[Query],
    validation: Sequence[Query],
    validation_no_shift: Sequence[Query],
    alpha: float,
    seed: int,
    include_ablation: bool,
) -> List[Any]:
    layouts: List[Any] = [
        FastSegmentTree("balanced", monoid, values, train, split_balanced, alpha, seed),
        IterativeSegmentTree(monoid, values),
        FastSegmentTree("operator_greedy_fast", monoid, values, train, make_scored_split("all"), alpha, seed + 1),
        FastSegmentTree("oast_fast", monoid, values, train, make_scored_split("all"), alpha, seed + 2),
        FastSegmentTree("oast_no_future", monoid, values, train, make_scored_split("all", use_future=False), alpha, seed + 3),
        FastSegmentTree("oast_no_balance", monoid, values, train, make_scored_split("all", use_balance=False), alpha, seed + 4),
    ]
    if include_ablation:
        for mode in ("midpoint", "quantiles", "workload", "heat", "complexity", "random", "all"):
            layouts.append(FastSegmentTree(f"candidate_{mode}", monoid, values, train, make_scored_split(mode), alpha, seed + 100 + len(layouts)))
    layouts.append(FastPortfolio("oast_fast_portfolio_no_shift", build_portfolio_candidates(monoid, values, train, seed + 20), validation_no_shift))
    layouts.append(FastPortfolio("oast_fast_portfolio", build_portfolio_candidates(monoid, values, train, seed + 40), validation))
    if monoid_name == "sum":
        layouts.append(FenwickSum(values))
    return layouts


def write_row(config: Dict[str, Any], layout: Any, qmetrics: Any, umetrics: Any, seed: int, alpha: float, repeats: int) -> Dict[str, Any]:
    return {
        "seed": seed,
        "profile": config["profile"],
        "monoid": config["monoid"],
        "distribution": config["distribution"],
        "train_workload": config["train"],
        "test_workload": config["test"],
        "n": config["n"],
        "train_q": config["train_q"],
        "validation_q": config["validation_q"],
        "shifted_validation_probes": config["shifted_validation_probes"],
        "test_q": config["test_q"],
        "alpha": alpha,
        "timing_repeats": repeats,
        "layout": layout.name,
        "selected_layout": getattr(layout, "selected_name", ""),
        "build_ms": layout.build_ns / 1e6,
        "query_total_ms": qmetrics.total_ns / 1e6,
        "avg_query_us": qmetrics.avg_us,
        "p50_query_us": qmetrics.p50_us,
        "p95_query_us": qmetrics.p95_us,
        "p99_query_us": qmetrics.p99_us,
        "combine_calls_per_query": qmetrics.combine_calls / max(1, config["test_q"]),
        "estimated_cost_per_query": qmetrics.estimated_cost / max(1, config["test_q"]),
        "measured_combine_us_per_query": (qmetrics.measured_combine_ns / 1000.0) / max(1, config["test_q"]),
        "update_avg_us": umetrics.avg_us,
        "memory_units": layout.memory_units(),
        "node_count": layout.node_count(),
        "height": layout.height(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["key", "large", "shift", "alpha"], default="key")
    parser.add_argument("--seeds", default="20260507,20260608,20260709,20260810,20260911")
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--out", default="v4_supplemental_results.csv")
    args = parser.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    rows: List[Dict[str, Any]] = []
    correctness_rows: List[Dict[str, Any]] = []
    result_dir = ROOT / "data" / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    cfgs = configs(args.profile)
    for cidx, cfg in enumerate(cfgs):
        cfg = {
            **cfg,
            "profile": args.profile,
            "train_q": 220 if cfg["n"] <= 512 else 300,
            "validation_q": 0,
            "shifted_validation_probes": 0,
            "test_q": 360 if cfg["n"] <= 512 else 480,
            "updates": 24,
        }
        for sidx, base_seed in enumerate(seeds):
            seed = base_seed + cidx * 1009
            print(f"{args.profile} {cidx+1}/{len(cfgs)} seed={seed} {cfg['monoid']} {cfg['distribution']} {cfg['train']}->{cfg['test']} n={cfg['n']}", flush=True)
            monoid = make_monoid(cfg["monoid"])
            values = generate_array(cfg["monoid"], cfg["distribution"], cfg["n"], seed)
            train = shifted_queries(cfg["n"], cfg["train_q"], cfg["train"], seed + 11)
            validation_no_shift = train[:: max(1, len(train) // 60)]
            shifted_validation = generate_queries(cfg["n"], max(24, cfg["train_q"] // 10), "shifted", seed + 17)
            validation = validation_no_shift + shifted_validation
            cfg = {
                **cfg,
                "validation_q": len(validation),
                "shifted_validation_probes": len(shifted_validation),
            }
            test = shifted_queries(cfg["n"], cfg["test_q"], cfg["test"], seed + 23)
            updates = generate_updates(cfg["n"], cfg["updates"], "hot" if cfg["train"] == "hot" else "uniform", seed + 37)
            layouts = build_layouts(monoid, cfg["monoid"], values, train, validation, validation_no_shift, args.alpha, seed, include_ablation=args.profile == "key")
            correct, message = correctness_check(monoid, values, layouts, test, max_checks=30)
            correctness_rows.append({**cfg, "seed": seed, "correct": int(correct), "message": message})
            if not correct:
                raise AssertionError(message)
            for layout in layouts:
                qm = benchmark_queries_repeated(layout, test, args.warmup_runs, args.timing_repeats)
                um = benchmark_updates(layout, cfg["monoid"], cfg["distribution"], cfg["n"], updates, seed)
                rows.append(write_row(cfg, layout, qm, um, seed, args.alpha, args.timing_repeats))

    results_path = result_dir / args.out
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    correctness_path = result_dir / args.out.replace(".csv", "_correctness.csv")
    with correctness_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(correctness_rows[0].keys()))
        writer.writeheader()
        writer.writerows(correctness_rows)
    print(results_path)
    print(correctness_path)


if __name__ == "__main__":
    main()
