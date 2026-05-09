from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Dict, Iterable, List, Sequence, Tuple

MOD = 1_000_000_007


@dataclass
class CombineStats:
    combine_calls: int = 0
    estimated_cost: float = 0.0
    measured_ns: int = 0
    bytes_touched: int = 0

    def add(self, estimated: float, measured_ns: int, bytes_touched: int) -> None:
        self.combine_calls += 1
        self.estimated_cost += estimated
        self.measured_ns += measured_ns
        self.bytes_touched += bytes_touched

    def extend(self, other: "CombineStats") -> None:
        self.combine_calls += other.combine_calls
        self.estimated_cost += other.estimated_cost
        self.measured_ns += other.measured_ns
        self.bytes_touched += other.bytes_touched


class Monoid:
    name = "monoid"

    def identity(self) -> Any:
        raise NotImplementedError

    def from_value(self, value: Any) -> Any:
        raise NotImplementedError

    def _combine(self, left: Any, right: Any) -> Any:
        raise NotImplementedError

    def summary_size(self, summary: Any) -> int:
        raise NotImplementedError

    def estimated_combine_cost(self, left: Any, right: Any) -> float:
        raise NotImplementedError

    def bytes_touched(self, left: Any, right: Any) -> int:
        return 8 * (self.summary_size(left) + self.summary_size(right))

    def combine(self, left: Any, right: Any, stats: CombineStats | None = None) -> Any:
        if stats is None:
            return self._combine(left, right)
        estimated = self.estimated_combine_cost(left, right)
        bytes_touched = self.bytes_touched(left, right)
        start = perf_counter_ns()
        out = self._combine(left, right)
        stats.add(estimated, perf_counter_ns() - start, bytes_touched)
        return out

    def equal(self, left: Any, right: Any) -> bool:
        return left == right


class SumMonoid(Monoid):
    name = "sum"

    def identity(self) -> int:
        return 0

    def from_value(self, value: int) -> int:
        return int(value)

    def _combine(self, left: int, right: int) -> int:
        return left + right

    def summary_size(self, summary: int) -> int:
        return 1

    def estimated_combine_cost(self, left: int, right: int) -> float:
        return 1.0


@dataclass(frozen=True)
class SparseMatrix:
    k: int
    rows: Tuple[Tuple[Tuple[int, int], ...], ...]

    @property
    def nnz(self) -> int:
        return sum(len(row) for row in self.rows)


class SparseMatrixMonoid(Monoid):
    name = "sparse_matrix"

    def __init__(self, k: int = 18):
        self.k = k
        self._identity = self._make_identity(k)

    @staticmethod
    def _make_identity(k: int) -> SparseMatrix:
        return SparseMatrix(k, tuple(tuple([(i, 1)]) for i in range(k)))

    def identity(self) -> SparseMatrix:
        return self._identity

    def from_value(self, value: SparseMatrix | Dict[Tuple[int, int], int]) -> SparseMatrix:
        if isinstance(value, SparseMatrix):
            return value
        rows: List[List[Tuple[int, int]]] = [[] for _ in range(self.k)]
        for (i, j), v in value.items():
            if v % MOD:
                rows[i].append((j, v % MOD))
        return SparseMatrix(self.k, tuple(tuple(sorted(row)) for row in rows))

    def _combine(self, left: SparseMatrix, right: SparseMatrix) -> SparseMatrix:
        rows: List[Tuple[Tuple[int, int], ...]] = []
        for i, row in enumerate(left.rows):
            acc: Dict[int, int] = {}
            for t, av in row:
                for j, bv in right.rows[t]:
                    acc[j] = (acc.get(j, 0) + av * bv) % MOD
            rows.append(tuple(sorted((j, v) for j, v in acc.items() if v)))
        return SparseMatrix(left.k, tuple(rows))

    def summary_size(self, summary: SparseMatrix) -> int:
        return summary.nnz + 1

    def estimated_combine_cost(self, left: SparseMatrix, right: SparseMatrix) -> float:
        ops = 0
        right_row_sizes = [len(row) for row in right.rows]
        for row in left.rows:
            for t, _ in row:
                ops += right_row_sizes[t]
        return float(max(1, ops))


@dataclass(frozen=True)
class CompressedFunction:
    k: int
    # Each run is (start inclusive, end exclusive, value).
    runs: Tuple[Tuple[int, int, int], ...]
    starts: Tuple[int, ...]

    def eval(self, x: int) -> int:
        idx = bisect_right(self.starts, x) - 1
        return self.runs[idx][2]


class CompressedFunctionMonoid(Monoid):
    name = "function_composition"

    def __init__(self, k: int = 96):
        self.k = k
        self._identity = self._compress(list(range(k)))

    def _compress(self, mapping: Sequence[int]) -> CompressedFunction:
        runs: List[Tuple[int, int, int]] = []
        start = 0
        current = mapping[0]
        for i, value in enumerate(mapping[1:], 1):
            if value != current:
                runs.append((start, i, current))
                start = i
                current = value
        runs.append((start, len(mapping), current))
        return CompressedFunction(self.k, tuple(runs), tuple(run[0] for run in runs))

    def identity(self) -> CompressedFunction:
        return self._identity

    def from_value(self, value: CompressedFunction | Sequence[int]) -> CompressedFunction:
        if isinstance(value, CompressedFunction):
            return value
        return self._compress(value)

    def _combine(self, left: CompressedFunction, right: CompressedFunction) -> CompressedFunction:
        # Segment summaries compose left-to-right as right after left.
        mapped: List[int] = []
        for start, end, value in left.runs:
            out = right.eval(value)
            mapped.extend([out] * (end - start))
        return self._compress(mapped)

    def summary_size(self, summary: CompressedFunction) -> int:
        return len(summary.runs)

    def estimated_combine_cost(self, left: CompressedFunction, right: CompressedFunction) -> float:
        # Evaluating one point per left run against a compressed right function.
        return float(max(1, len(left.runs) * (1 + (len(right.runs).bit_length()))))


class FrequencyMapMonoid(Monoid):
    name = "frequency_map"

    def identity(self) -> Dict[int, int]:
        return {}

    def from_value(self, value: int | Dict[int, int]) -> Dict[int, int]:
        if isinstance(value, dict):
            return dict(value)
        return {int(value): 1}

    def _combine(self, left: Dict[int, int], right: Dict[int, int]) -> Dict[int, int]:
        if len(left) >= len(right):
            out = dict(left)
            other = right
        else:
            out = dict(right)
            other = left
        for key, count in other.items():
            out[key] = out.get(key, 0) + count
        return out

    def summary_size(self, summary: Dict[int, int]) -> int:
        return len(summary)

    def estimated_combine_cost(self, left: Dict[int, int], right: Dict[int, int]) -> float:
        return float(max(1, min(len(left), len(right))))


def combine_all(monoid: Monoid, summaries: Iterable[Any]) -> Any:
    out = monoid.identity()
    for summary in summaries:
        out = monoid.combine(out, summary)
    return out
