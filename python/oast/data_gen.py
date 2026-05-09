from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .monoids import (
    CompressedFunction,
    CompressedFunctionMonoid,
    SparseMatrix,
    SparseMatrixMonoid,
)


def hot_region(n: int) -> Tuple[int, int]:
    width = max(8, n // 4)
    start = n // 2 - width // 2
    return start, min(n - 1, start + width - 1)


def generate_array(monoid_name: str, distribution: str, n: int, seed: int) -> List[Any]:
    rnd = random.Random(seed)
    if monoid_name == "sum":
        return [rnd.randint(0, 100) for _ in range(n)]
    if monoid_name == "sparse_matrix":
        return generate_sparse_matrices(n, distribution, rnd)
    if monoid_name == "function_composition":
        return generate_functions(n, distribution, rnd)
    if monoid_name == "frequency_map":
        return generate_frequency_values(n, distribution, rnd)
    raise ValueError(f"unknown monoid {monoid_name}")


def generate_sparse_matrices(n: int, distribution: str, rnd: random.Random, k: int = 18) -> List[SparseMatrix]:
    monoid = SparseMatrixMonoid(k=k)
    h0, h1 = hot_region(n)

    def density_at(i: int) -> float:
        if distribution == "uniform":
            return 0.08
        if distribution == "sparse_to_dense":
            frac = i / max(1, n - 1)
            if frac < 0.25:
                return 0.025
            if frac < 0.5:
                return 0.07
            if frac < 0.75:
                return 0.16
            return 0.34
        if distribution == "dense_to_sparse":
            return 0.34 - 0.31 * (i / max(1, n - 1))
        if distribution == "alternating":
            return 0.035 if (i // max(4, n // 16)) % 2 == 0 else 0.30
        if distribution == "hot_expensive":
            return 0.34 if h0 <= i <= h1 else 0.035
        return 0.08

    out: List[SparseMatrix] = []
    for i in range(n):
        d = density_at(i)
        entries: Dict[Tuple[int, int], int] = {}
        for r in range(k):
            for c in range(k):
                if rnd.random() < d:
                    entries[(r, c)] = rnd.randint(1, 9)
        if not entries:
            entries[(rnd.randrange(k), rnd.randrange(k))] = rnd.randint(1, 9)
        out.append(monoid.from_value(entries))
    return out


def _random_run_mapping(k: int, run_count: int, rnd: random.Random) -> List[int]:
    run_count = max(1, min(k, run_count))
    if run_count == k:
        return [rnd.randrange(k) for _ in range(k)]
    cuts = sorted(rnd.sample(range(1, k), run_count - 1))
    bounds = [0] + cuts + [k]
    mapping: List[int] = []
    previous = None
    for a, b in zip(bounds, bounds[1:]):
        value = rnd.randrange(k)
        if value == previous:
            value = (value + 1) % k
        mapping.extend([value] * (b - a))
        previous = value
    return mapping


def generate_functions(n: int, distribution: str, rnd: random.Random, k: int = 96) -> List[CompressedFunction]:
    monoid = CompressedFunctionMonoid(k=k)
    h0, h1 = hot_region(n)

    def runs_at(i: int) -> int:
        if distribution == "uniform":
            return 8
        if distribution == "compressible_to_incompressible":
            frac = i / max(1, n - 1)
            return int(3 + frac * (k - 3))
        if distribution == "alternating":
            return 3 if (i // max(4, n // 16)) % 2 == 0 else k
        if distribution == "hot_expensive":
            return k if h0 <= i <= h1 else 3
        return 8

    return [monoid.from_value(_random_run_mapping(k, runs_at(i), rnd)) for i in range(n)]


def generate_frequency_values(n: int, distribution: str, rnd: random.Random) -> List[int]:
    h0, h1 = hot_region(n)
    out: List[int] = []
    for i in range(n):
        if distribution == "uniform":
            domain = 256
        elif distribution == "block_structured":
            domain = 12
        elif distribution == "alternating":
            domain = 8 if (i // max(4, n // 16)) % 2 == 0 else 512
        elif distribution == "hot_expensive":
            domain = 1024 if h0 <= i <= h1 else 8
        else:
            domain = 128
        base = 0 if distribution != "block_structured" else (i // max(4, n // 8)) * domain
        out.append(base + rnd.randrange(domain))
    return out


def persist_array_metadata(path: Path, monoid_name: str, distribution: str, n: int, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "monoid": monoid_name,
        "distribution": distribution,
        "n": n,
        "seed": seed,
        "note": "Raw arrays may contain non-JSON Python summaries; experiments are reproducible from this metadata.",
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
