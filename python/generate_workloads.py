#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from oast.workload import generate_queries, save_queries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", default="hot")
    parser.add_argument("--n", type=int, default=192)
    parser.add_argument("--count", type=int, default=650)
    parser.add_argument("--seed", type=int, default=20260518)
    args = parser.parse_args()
    queries = generate_queries(args.n, args.count, args.kind, args.seed)
    out = ROOT / "data" / "workloads" / f"{args.kind}_{args.n}_{args.count}_{args.seed}.csv"
    save_queries(out, queries)
    print(out)


if __name__ == "__main__":
    main()
