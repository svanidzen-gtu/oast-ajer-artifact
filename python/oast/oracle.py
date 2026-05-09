from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

from .layouts import LayoutContext, RangeSummaryCache, SegmentTree
from .monoids import Monoid
from .workload import Query, query_heat


def make_oracle_split_policy(best: Dict[Tuple[int, int], int]):
    def split(l: int, r: int, ctx: LayoutContext) -> int:
        return best.get((l, r), (l + r) // 2)

    return split


def oracle_dp_splits(
    monoid: Monoid,
    values: Sequence[Any],
    train_queries: Sequence[Query],
    alpha: float,
    seed: int = 0,
) -> Dict[Tuple[int, int], int]:
    leaf_summaries = [monoid.from_value(v) for v in values]
    import random

    ctx = LayoutContext(
        monoid=monoid,
        leaf_summaries=leaf_summaries,
        train_queries=train_queries,
        alpha=alpha,
        rng=random.Random(seed),
        cache=RangeSummaryCache(monoid, leaf_summaries),
        heat=query_heat(len(values), train_queries) if train_queries else [0.0] * len(values),
        leaf_sizes=[monoid.summary_size(summary) for summary in leaf_summaries],
        max_query_sample=10_000,
    )
    n = len(values)
    dp: Dict[Tuple[int, int], float] = {}
    best: Dict[Tuple[int, int], int] = {}
    for i in range(n):
        dp[(i, i)] = 0.0
    for length in range(2, n + 1):
        for l in range(0, n - length + 1):
            r = l + length - 1
            lo, hi = ctx.legal_bounds(l, r)
            best_cost = math.inf
            best_s = (l + r) // 2
            for s in range(lo, hi + 1):
                cost = dp[(l, s)] + dp[(s + 1, r)] + _oracle_local_total_cost(l, r, s, ctx)
                if cost < best_cost:
                    best_cost = cost
                    best_s = s
            dp[(l, r)] = best_cost
            best[(l, r)] = best_s
    return best


def _oracle_local_total_cost(l: int, r: int, split: int, ctx: LayoutContext) -> float:
    score = 0.0
    touched = 0
    for ql, qr in ctx.train_queries:
        a = max(l, ql)
        b = min(r, qr)
        if a > b:
            continue
        touched += 1
        if a <= split < b and not (a == l and b == r):
            left_summary = ctx.cache.get(a, split)
            right_summary = ctx.cache.get(split + 1, b)
            score += ctx.monoid.estimated_combine_cost(left_summary, right_summary)
        else:
            score += 0.04
    length = r - l + 1
    imbalance = abs((split - l + 1) - (r - split)) / length
    score += 0.15 * touched * imbalance
    return score


def build_oracle_tree(
    monoid: Monoid,
    values: Sequence[Any],
    train_queries: Sequence[Query],
    alpha: float,
    seed: int,
) -> SegmentTree:
    splits = oracle_dp_splits(monoid, values, train_queries, alpha=alpha, seed=seed)
    return SegmentTree(
        name="oracle_dp",
        monoid=monoid,
        values=values,
        split_policy=make_oracle_split_policy(splits),
        train_queries=train_queries,
        alpha=alpha,
        seed=seed,
    )
