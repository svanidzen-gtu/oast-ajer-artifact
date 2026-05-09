from __future__ import annotations

import math
import random
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .learned_model import LearnedCostModel, pair_features
from .monoids import CombineStats, Monoid
from .workload import Query, query_heat


class RangeSummaryCache:
    def __init__(self, monoid: Monoid, leaf_summaries: Sequence[Any]):
        self.monoid = monoid
        self.leaf_summaries = leaf_summaries
        self.cache: Dict[Tuple[int, int], Any] = {}
        self.size = 1
        while self.size < len(leaf_summaries):
            self.size *= 2
        self.tree: Optional[List[Any]] = None

    def _ensure_tree(self) -> None:
        if self.tree is not None:
            return
        tree = [self.monoid.identity() for _ in range(2 * self.size)]
        for i, summary in enumerate(self.leaf_summaries):
            tree[self.size + i] = summary
        for i in range(self.size - 1, 0, -1):
            tree[i] = self.monoid.combine(tree[2 * i], tree[2 * i + 1])
        self.tree = tree

    def get(self, l: int, r: int) -> Any:
        if l > r:
            return self.monoid.identity()
        key = (l, r)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        self._ensure_tree()
        assert self.tree is not None
        left_parts: List[Any] = []
        right_parts: List[Any] = []
        ql = l + self.size
        qr = r + self.size
        while ql <= qr:
            if ql % 2 == 1:
                left_parts.append(self.tree[ql])
                ql += 1
            if qr % 2 == 0:
                right_parts.append(self.tree[qr])
                qr -= 1
            ql //= 2
            qr //= 2
        parts = left_parts + list(reversed(right_parts))
        out = parts[0]
        for part in parts[1:]:
            out = self.monoid.combine(out, part)
        self.cache[key] = out
        return out


@dataclass
class LayoutContext:
    monoid: Monoid
    leaf_summaries: Sequence[Any]
    train_queries: Sequence[Query]
    alpha: float
    rng: random.Random
    cache: RangeSummaryCache
    heat: Sequence[float]
    leaf_sizes: Sequence[float]
    learned_model: Optional[LearnedCostModel] = None
    max_query_sample: int = 260

    def legal_bounds(self, l: int, r: int) -> Tuple[int, int]:
        length = r - l + 1
        min_left = max(1, int(math.ceil(self.alpha * length)))
        max_left = min(length - 1, int(math.floor((1.0 - self.alpha) * length)))
        return l + min_left - 1, l + max_left - 1


class Node:
    __slots__ = ("l", "r", "split", "left", "right", "summary", "height")

    def __init__(self, l: int, r: int, summary: Any):
        self.l = l
        self.r = r
        self.split: Optional[int] = None
        self.left: Optional["Node"] = None
        self.right: Optional["Node"] = None
        self.summary = summary
        self.height = 1

    @property
    def is_leaf(self) -> bool:
        return self.l == self.r


SplitPolicy = Callable[[int, int, LayoutContext], int]


def _clamp_split(split: int, l: int, r: int, ctx: LayoutContext) -> int:
    lo, hi = ctx.legal_bounds(l, r)
    return min(max(split, lo), hi)


def balanced_split(l: int, r: int, ctx: LayoutContext) -> int:
    return _clamp_split((l + r) // 2, l, r, ctx)


def _weighted_median_split(l: int, r: int, ctx: LayoutContext) -> int:
    lo, hi = ctx.legal_bounds(l, r)
    total = sum(ctx.heat[l : r + 1])
    if total <= 0:
        return balanced_split(l, r, ctx)
    running = 0.0
    target = total / 2.0
    best = lo
    for s in range(l, r):
        running += ctx.heat[s]
        if running >= target:
            best = s
            break
    return min(max(best, lo), hi)


def frequency_split(l: int, r: int, ctx: LayoutContext) -> int:
    return _weighted_median_split(l, r, ctx)


def _leaf_complexities(ctx: LayoutContext) -> List[float]:
    return list(ctx.leaf_sizes)


def hybrid_split(l: int, r: int, ctx: LayoutContext) -> int:
    lo, hi = ctx.legal_bounds(l, r)
    if r - l < 10:
        return balanced_split(l, r, ctx)
    complexities = _leaf_complexities(ctx)
    best_s = balanced_split(l, r, ctx)
    best_gain = -1.0
    for s in range(lo, hi + 1):
        left_avg = sum(complexities[l : s + 1]) / (s - l + 1)
        right_avg = sum(complexities[s + 1 : r + 1]) / (r - s)
        heat_near = sum(ctx.heat[max(l, s - 2) : min(r, s + 3) + 1])
        gain = abs(left_avg - right_avg) * (1.0 + heat_near / max(1.0, len(ctx.train_queries)))
        if gain > best_gain:
            best_gain = gain
            best_s = s
    return best_s


def _candidate_splits(l: int, r: int, ctx: LayoutContext) -> List[int]:
    lo, hi = ctx.legal_bounds(l, r)
    mid = (l + r) // 2
    candidates = {lo, hi, _clamp_split(mid, l, r, ctx), _weighted_median_split(l, r, ctx)}
    length = r - l + 1
    for frac in (0.25, 0.30, 0.33, 0.40, 0.50, 0.60, 0.67, 0.70, 0.75):
        candidates.add(_clamp_split(l + int(length * frac) - 1, l, r, ctx))
    change_points: List[Tuple[float, int]] = []
    for s in range(l, r):
        local_heat = ctx.heat[s] + ctx.heat[s + 1]
        change = abs(ctx.leaf_sizes[s] - ctx.leaf_sizes[s + 1])
        change_points.append((change * (1.0 + local_heat / max(1.0, len(ctx.train_queries))), s))
    for _, s in sorted(change_points, reverse=True)[:6]:
        candidates.add(_clamp_split(s, l, r, ctx))
    for ql, qr in ctx.train_queries:
        if l <= ql - 1 <= r - 1:
            candidates.add(_clamp_split(ql - 1, l, r, ctx))
        if l <= qr <= r - 1:
            candidates.add(_clamp_split(qr, l, r, ctx))
    if length > 32:
        for _ in range(8):
            candidates.add(ctx.rng.randint(lo, hi))
    return sorted(s for s in candidates if lo <= s <= hi)


def _sample_relevant_queries(l: int, r: int, ctx: LayoutContext) -> List[Query]:
    relevant = [q for q in ctx.train_queries if not (q[1] < l or q[0] > r)]
    if len(relevant) <= ctx.max_query_sample:
        return relevant
    stride = max(1, len(relevant) // ctx.max_query_sample)
    return relevant[::stride][: ctx.max_query_sample]


def _predicted_pair_cost(ctx: LayoutContext, left: Any, right: Any, learned: bool) -> float:
    estimated = ctx.monoid.estimated_combine_cost(left, right)
    if learned and ctx.learned_model is not None:
        predicted = ctx.learned_model.predict_cost(pair_features(ctx.monoid, left, right))
        return 0.85 * estimated + 0.15 * predicted
    return estimated


def _future_routing_estimate(
    ctx: LayoutContext,
    a: int,
    b: int,
    child_l: int,
    child_r: int,
    learned: bool,
) -> float:
    if a > b or (a <= child_l and child_r <= b):
        return 0.02
    child_len = child_r - child_l + 1
    if child_len <= 1:
        return 0.02
    summary = ctx.cache.get(a, b)
    self_cost = _predicted_pair_cost(ctx, summary, summary, learned)
    unit = max(float(ctx.monoid.summary_size(summary)), math.sqrt(max(1.0, self_cost)))
    return 0.025 * math.log2(child_len + 1.0) * unit


def _local_split_score(l: int, r: int, split: int, ctx: LayoutContext, learned: bool) -> float:
    queries = _sample_relevant_queries(l, r, ctx)
    if not queries:
        return abs((split - l + 1) - (r - split)) * 0.01
    score = 0.0
    for ql, qr in queries:
        a = max(l, ql)
        b = min(r, qr)
        if a > b:
            continue
        # Query fully covered by this node returns a stored summary and pays no
        # local merge. Partial crossing queries expose the operator-sensitive cost.
        if a <= split < b and not (a == l and b == r):
            left_summary = ctx.cache.get(a, split)
            right_summary = ctx.cache.get(split + 1, b)
            score += _predicted_pair_cost(ctx, left_summary, right_summary, learned)
            score += _future_routing_estimate(ctx, a, split, l, split, learned)
            score += _future_routing_estimate(ctx, split + 1, b, split + 1, r, learned)
        else:
            if b <= split:
                score += _future_routing_estimate(ctx, a, b, l, split, learned)
            elif a > split:
                score += _future_routing_estimate(ctx, a, b, split + 1, r, learned)
            else:
                score += 0.04
    length = r - l + 1
    imbalance = abs((split - l + 1) - (r - split)) / length
    score += 0.15 * len(queries) * imbalance
    return score / max(1, len(queries))


def greedy_split(l: int, r: int, ctx: LayoutContext) -> int:
    candidates = _candidate_splits(l, r, ctx)
    return min(candidates, key=lambda s: _local_split_score(l, r, s, ctx, learned=False))


def learned_split(l: int, r: int, ctx: LayoutContext) -> int:
    candidates = _candidate_splits(l, r, ctx)
    return min(candidates, key=lambda s: _local_split_score(l, r, s, ctx, learned=True))


class SegmentTree:
    def __init__(
        self,
        name: str,
        monoid: Monoid,
        values: Sequence[Any],
        split_policy: SplitPolicy,
        train_queries: Sequence[Query] = (),
        alpha: float = 0.25,
        learned_model: Optional[LearnedCostModel] = None,
        seed: int = 0,
    ):
        self.name = name
        self.monoid = monoid
        self.values = list(values)
        self.leaf_summaries = [monoid.from_value(v) for v in values]
        self.ctx = LayoutContext(
            monoid=monoid,
            leaf_summaries=self.leaf_summaries,
            train_queries=train_queries,
            alpha=alpha,
            rng=random.Random(seed),
            cache=RangeSummaryCache(monoid, self.leaf_summaries),
            heat=query_heat(len(values), train_queries) if train_queries else [0.0] * len(values),
            leaf_sizes=[monoid.summary_size(summary) for summary in self.leaf_summaries],
            learned_model=learned_model,
        )
        self.build_stats = CombineStats()
        self.build_ns = 0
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


class ValidatedLayout:
    def __init__(self, name: str, candidates: Sequence[Any], validation_queries: Sequence[Query]):
        if not candidates:
            raise ValueError("ValidatedLayout needs at least one candidate")
        self.name = name
        self.candidates = list(candidates)
        start = perf_counter_ns()
        self.selected = min(self.candidates, key=lambda ds: self._validation_cost(ds, validation_queries))
        self.selection_ns = perf_counter_ns() - start
        self.build_ns = sum(getattr(ds, "build_ns", 0) for ds in self.candidates) + self.selection_ns
        self.build_stats = CombineStats()
        for ds in self.candidates:
            stats = getattr(ds, "build_stats", None)
            if stats is not None:
                self.build_stats.extend(stats)
        self.selected_name = self.selected.name

    @staticmethod
    def _validation_cost(ds: Any, validation_queries: Sequence[Query]) -> float:
        if not validation_queries:
            return 0.0
        stats = CombineStats()
        start = perf_counter_ns()
        for l, r in validation_queries:
            ds.query(l, r, stats)
        elapsed_us = (perf_counter_ns() - start) / 1000.0
        return elapsed_us + 0.02 * stats.estimated_cost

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


class IterativeSegmentTree:
    def __init__(self, monoid: Monoid, values: Sequence[Any]):
        self.name = "iterative"
        self.monoid = monoid
        self.n = len(values)
        self.size = 1
        while self.size < self.n:
            self.size *= 2
        self.tree = [monoid.identity() for _ in range(2 * self.size)]
        self.build_stats = CombineStats()
        start = perf_counter_ns()
        for i, value in enumerate(values):
            self.tree[self.size + i] = monoid.from_value(value)
        for i in range(self.size - 1, 0, -1):
            self.tree[i] = monoid.combine(self.tree[2 * i], self.tree[2 * i + 1], self.build_stats)
        self.build_ns = perf_counter_ns() - start

    def query(self, l: int, r: int, stats: Optional[CombineStats] = None) -> Any:
        l += self.size
        r += self.size
        left_parts: List[Any] = []
        right_parts: List[Any] = []
        while l <= r:
            if l % 2 == 1:
                left_parts.append(self.tree[l])
                l += 1
            if r % 2 == 0:
                right_parts.append(self.tree[r])
                r -= 1
            l //= 2
            r //= 2
        out = self.monoid.identity()
        used = False
        for part in left_parts:
            out = part if not used else self.monoid.combine(out, part, stats)
            used = True
        for part in reversed(right_parts):
            out = part if not used else self.monoid.combine(out, part, stats)
            used = True
        return out if used else self.monoid.identity()

    def update(self, index: int, value: Any, stats: Optional[CombineStats] = None) -> None:
        pos = self.size + index
        self.tree[pos] = self.monoid.from_value(value)
        pos //= 2
        while pos:
            self.tree[pos] = self.monoid.combine(self.tree[2 * pos], self.tree[2 * pos + 1], stats)
            pos //= 2

    def memory_units(self) -> int:
        return sum(self.monoid.summary_size(summary) for summary in self.tree[1:])

    def node_count(self) -> int:
        return len(self.tree) - 1

    def height(self) -> int:
        return self.size.bit_length()


class SqrtDecomposition:
    def __init__(self, monoid: Monoid, values: Sequence[Any], block_size: Optional[int] = None):
        self.name = "sqrt"
        self.monoid = monoid
        self.values = list(values)
        self.n = len(values)
        self.block_size = block_size or max(1, int(math.sqrt(self.n)))
        self.block_count = (self.n + self.block_size - 1) // self.block_size
        self.leaves = [monoid.from_value(v) for v in values]
        self.blocks = [monoid.identity() for _ in range(self.block_count)]
        self.build_stats = CombineStats()
        start = perf_counter_ns()
        for b in range(self.block_count):
            self._rebuild_block(b, self.build_stats)
        self.build_ns = perf_counter_ns() - start

    def _rebuild_block(self, b: int, stats: Optional[CombineStats]) -> None:
        start = b * self.block_size
        end = min(self.n, start + self.block_size)
        if start >= end:
            self.blocks[b] = self.monoid.identity()
            return
        out = self.leaves[start]
        for i in range(start + 1, end):
            out = self.monoid.combine(out, self.leaves[i], stats)
        self.blocks[b] = out

    def query(self, l: int, r: int, stats: Optional[CombineStats] = None) -> Any:
        parts: List[Any] = []
        i = l
        while i <= r:
            if i % self.block_size == 0 and i + self.block_size - 1 <= r:
                parts.append(self.blocks[i // self.block_size])
                i += self.block_size
            else:
                parts.append(self.leaves[i])
                i += 1
        if not parts:
            return self.monoid.identity()
        out = parts[0]
        for part in parts[1:]:
            out = self.monoid.combine(out, part, stats)
        return out

    def update(self, index: int, value: Any, stats: Optional[CombineStats] = None) -> None:
        self.values[index] = value
        self.leaves[index] = self.monoid.from_value(value)
        self._rebuild_block(index // self.block_size, stats)

    def memory_units(self) -> int:
        return sum(self.monoid.summary_size(x) for x in self.leaves + self.blocks)

    def node_count(self) -> int:
        return self.n + self.block_count

    def height(self) -> int:
        return 2


class FenwickSum:
    def __init__(self, values: Sequence[int]):
        self.name = "fenwick"
        self.values = list(map(int, values))
        self.n = len(values)
        self.tree = [0] * (self.n + 1)
        self.build_stats = CombineStats()
        start = perf_counter_ns()
        for i, value in enumerate(self.values):
            self._add(i, value)
        self.build_ns = perf_counter_ns() - start

    def _add(self, index: int, delta: int) -> None:
        i = index + 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i

    def _prefix(self, index: int) -> int:
        out = 0
        i = index + 1
        while i > 0:
            out += self.tree[i]
            i -= i & -i
        return out

    def query(self, l: int, r: int, stats: Optional[CombineStats] = None) -> int:
        if stats is not None:
            stats.combine_calls += 2
            stats.estimated_cost += 2.0
            stats.bytes_touched += 16 * max(1, self.n.bit_length())
        return self._prefix(r) - (self._prefix(l - 1) if l > 0 else 0)

    def update(self, index: int, value: int, stats: Optional[CombineStats] = None) -> None:
        delta = int(value) - self.values[index]
        self.values[index] = int(value)
        self._add(index, delta)
        if stats is not None:
            stats.combine_calls += self.n.bit_length()
            stats.estimated_cost += float(self.n.bit_length())

    def memory_units(self) -> int:
        return len(self.tree)

    def node_count(self) -> int:
        return len(self.tree)

    def height(self) -> int:
        return self.n.bit_length()


def brute_force_query(monoid: Monoid, values: Sequence[Any], l: int, r: int) -> Any:
    out = monoid.from_value(values[l])
    for i in range(l + 1, r + 1):
        out = monoid.combine(out, monoid.from_value(values[i]))
    return out
