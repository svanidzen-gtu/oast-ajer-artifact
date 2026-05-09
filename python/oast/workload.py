from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from .data_gen import hot_region

Query = Tuple[int, int]
Update = Tuple[int, int]


def _range_from_center(n: int, center: int, radius: int, rnd: random.Random) -> Query:
    length = rnd.randint(1, max(1, radius))
    left = max(0, center - rnd.randint(0, length))
    right = min(n - 1, left + length - 1)
    return (left, right)


def generate_queries(n: int, count: int, kind: str, seed: int) -> List[Query]:
    rnd = random.Random(seed)
    h0, h1 = hot_region(n)
    queries: List[Query] = []

    if kind == "repeated":
        templates = [generate_queries(n, 1, "hot", seed + i)[0] for i in range(16)]
        return [templates[rnd.randrange(len(templates))] for _ in range(count)]

    for _ in range(count):
        if kind == "uniform":
            a = rnd.randrange(n)
            b = rnd.randrange(n)
            l, r = min(a, b), max(a, b)
        elif kind == "short":
            length = rnd.randint(1, max(2, n // 32))
            l = rnd.randint(0, n - length)
            r = l + length - 1
        elif kind == "long":
            length = rnd.randint(max(2, n // 4), n)
            l = rnd.randint(0, n - length)
            r = l + length - 1
        elif kind == "hot":
            if rnd.random() < 0.82:
                a = rnd.randint(h0, h1)
                b = rnd.randint(h0, h1)
                l, r = min(a, b), max(a, b)
            else:
                a = rnd.randrange(n)
                b = rnd.randrange(n)
                l, r = min(a, b), max(a, b)
        elif kind == "expensive_crossing":
            boundary = h0 if rnd.random() < 0.5 else h1
            radius = max(4, n // 5)
            l = max(0, boundary - rnd.randint(1, radius))
            r = min(n - 1, boundary + rnd.randint(1, radius))
        elif kind == "shifted":
            # Shift away from the training hot region.
            if rnd.random() < 0.75:
                zone_start = 0 if h0 > n // 3 else (2 * n) // 3
                zone_end = min(n - 1, zone_start + max(8, n // 4))
                a = rnd.randint(zone_start, zone_end)
                b = rnd.randint(zone_start, zone_end)
                l, r = min(a, b), max(a, b)
            else:
                a = rnd.randrange(n)
                b = rnd.randrange(n)
                l, r = min(a, b), max(a, b)
        else:
            center = rnd.randrange(n)
            l, r = _range_from_center(n, center, max(4, n // 12), rnd)
        queries.append((l, r))
    return queries


def generate_updates(n: int, count: int, kind: str, seed: int) -> List[Update]:
    rnd = random.Random(seed)
    h0, h1 = hot_region(n)
    updates: List[Update] = []
    for _ in range(count):
        if kind == "hot":
            index = rnd.randint(h0, h1)
        elif kind == "shifted":
            index = rnd.randint(0, max(0, h0 - 1)) if rnd.random() < 0.5 and h0 > 0 else rnd.randint(h1, n - 1)
        else:
            index = rnd.randrange(n)
        updates.append((index, rnd.randrange(1 << 30)))
    return updates


def query_heat(n: int, queries: Sequence[Query]) -> List[float]:
    diff = [0.0] * (n + 1)
    for l, r in queries:
        diff[l] += 1.0
        diff[r + 1] -= 1.0
    heat: List[float] = []
    running = 0.0
    for i in range(n):
        running += diff[i]
        heat.append(running)
    return heat


def save_queries(path: Path, queries: Iterable[Query]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["l", "r"])
        writer.writerows(queries)
