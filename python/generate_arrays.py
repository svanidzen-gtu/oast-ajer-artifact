#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from oast.data_gen import generate_array, persist_array_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--monoid", default="sparse_matrix")
    parser.add_argument("--distribution", default="hot_expensive")
    parser.add_argument("--n", type=int, default=192)
    parser.add_argument("--seed", type=int, default=20260507)
    args = parser.parse_args()
    generate_array(args.monoid, args.distribution, args.n, args.seed)
    out = ROOT / "data" / "arrays" / f"{args.monoid}_{args.distribution}_{args.n}_{args.seed}.json"
    persist_array_metadata(out, args.monoid, args.distribution, args.n, args.seed)
    print(out)


if __name__ == "__main__":
    main()
