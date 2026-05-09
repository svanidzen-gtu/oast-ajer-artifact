from __future__ import annotations

import statistics
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from .data_gen import generate_array
from .layouts import brute_force_query
from .monoids import CombineStats, Monoid
from .workload import Query, Update


@dataclass
class QueryMetrics:
    total_ns: int
    avg_us: float
    p50_us: float
    p95_us: float
    p99_us: float
    combine_calls: int
    estimated_cost: float
    measured_combine_ns: int
    bytes_touched: int


@dataclass
class UpdateMetrics:
    total_ns: int
    avg_us: float
    combine_calls: int
    estimated_cost: float
    measured_combine_ns: int


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    idx = min(len(sorted_values) - 1, max(0, int(round((p / 100.0) * (len(sorted_values) - 1)))))
    return sorted_values[idx]


def benchmark_queries(ds: Any, queries: Sequence[Query]) -> QueryMetrics:
    stats = CombineStats()
    durations: List[float] = []
    start_all = perf_counter_ns()
    for l, r in queries:
        start = perf_counter_ns()
        ds.query(l, r, stats)
        durations.append((perf_counter_ns() - start) / 1000.0)
    total_ns = perf_counter_ns() - start_all
    return QueryMetrics(
        total_ns=total_ns,
        avg_us=sum(durations) / max(1, len(durations)),
        p50_us=percentile(durations, 50),
        p95_us=percentile(durations, 95),
        p99_us=percentile(durations, 99),
        combine_calls=stats.combine_calls,
        estimated_cost=stats.estimated_cost,
        measured_combine_ns=stats.measured_ns,
        bytes_touched=stats.bytes_touched,
    )


def benchmark_queries_repeated(
    ds: Any,
    queries: Sequence[Query],
    warmup_runs: int = 1,
    repeats: int = 1,
) -> QueryMetrics:
    for _ in range(max(0, warmup_runs)):
        for l, r in queries:
            ds.query(l, r)
    if repeats <= 1:
        return benchmark_queries(ds, queries)

    runs = [benchmark_queries(ds, queries) for _ in range(repeats)]

    def median_metric(name: str) -> float:
        return statistics.median(getattr(run, name) for run in runs)

    # Combine counters are totals over a full query batch. Taking the median
    # run keeps the repeated-timing row paired with a realistic counter profile.
    median_run = min(runs, key=lambda run: abs(run.avg_us - median_metric("avg_us")))
    return QueryMetrics(
        total_ns=int(statistics.median(run.total_ns for run in runs)),
        avg_us=median_metric("avg_us"),
        p50_us=median_metric("p50_us"),
        p95_us=median_metric("p95_us"),
        p99_us=median_metric("p99_us"),
        combine_calls=median_run.combine_calls,
        estimated_cost=median_run.estimated_cost,
        measured_combine_ns=median_run.measured_combine_ns,
        bytes_touched=median_run.bytes_touched,
    )


def benchmark_updates(
    ds: Any,
    monoid_name: str,
    distribution: str,
    n: int,
    updates: Sequence[Update],
    seed: int,
) -> UpdateMetrics:
    replacement_values = generate_array(monoid_name, distribution, n, seed + 91_000)
    stats = CombineStats()
    durations: List[float] = []
    start_all = perf_counter_ns()
    for index, salt in updates:
        value = replacement_values[(index + salt) % n]
        start = perf_counter_ns()
        ds.update(index, value, stats)
        durations.append((perf_counter_ns() - start) / 1000.0)
    total_ns = perf_counter_ns() - start_all
    return UpdateMetrics(
        total_ns=total_ns,
        avg_us=sum(durations) / max(1, len(durations)),
        combine_calls=stats.combine_calls,
        estimated_cost=stats.estimated_cost,
        measured_combine_ns=stats.measured_ns,
    )


def correctness_check(
    monoid: Monoid,
    values: Sequence[Any],
    datasets: Sequence[Any],
    queries: Sequence[Query],
    max_checks: int = 80,
) -> Tuple[bool, str]:
    checks = queries[:max_checks]
    for qidx, (l, r) in enumerate(checks):
        expected = brute_force_query(monoid, values, l, r)
        for ds in datasets:
            got = ds.query(l, r)
            if not monoid.equal(expected, got):
                return False, f"{ds.name} mismatch on query {qidx} [{l},{r}]"
    return True, "ok"
