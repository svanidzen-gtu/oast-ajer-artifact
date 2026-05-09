#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from oast.data_gen import generate_array
from oast.layouts import SegmentTree, greedy_split, learned_split
from oast.learned_model import train_cost_model
from oast.workload import generate_queries
from run_experiments import make_monoid


def collect_splits(tree: SegmentTree) -> List[Dict[str, int]]:
    out: List[Dict[str, int]] = []
    stack = [tree.root]
    while stack:
        node = stack.pop()
        if node.split is not None:
            out.append({"l": node.l, "r": node.r, "split": node.split, "height": node.height})
        if node.left is not None:
            stack.append(node.left)
        if node.right is not None:
            stack.append(node.right)
    return sorted(out, key=lambda x: (x["l"], x["r"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--monoid", default="sparse_matrix")
    parser.add_argument("--distribution", default="hot_expensive")
    parser.add_argument("--workload", default="hot")
    parser.add_argument("--layout", choices=["operator_greedy", "learned"], default="learned")
    parser.add_argument("--n", type=int, default=192)
    parser.add_argument("--train-q", type=int, default=650)
    parser.add_argument("--seed", type=int, default=20260507)
    parser.add_argument("--alpha", type=float, default=0.25)
    args = parser.parse_args()

    monoid = make_monoid(args.monoid)
    values = generate_array(args.monoid, args.distribution, args.n, args.seed)
    train_queries = generate_queries(args.n, args.train_q, args.workload, args.seed + 11)
    train_queries = train_queries + generate_queries(args.n, max(32, args.train_q // 8), "uniform", args.seed + 1337)
    model = train_cost_model(monoid, [monoid.from_value(v) for v in values], args.seed + 71)
    policy = learned_split if args.layout == "learned" else greedy_split
    tree = SegmentTree(
        args.layout,
        monoid,
        values,
        policy,
        train_queries=train_queries,
        alpha=args.alpha,
        learned_model=model if args.layout == "learned" else None,
        seed=args.seed,
    )
    out = ROOT / "data" / "layouts" / f"{args.layout}_{args.monoid}_{args.distribution}_{args.workload}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "layout": args.layout,
                "monoid": args.monoid,
                "distribution": args.distribution,
                "workload": args.workload,
                "n": args.n,
                "alpha": args.alpha,
                "height": tree.height(),
                "splits": collect_splits(tree),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(out)


if __name__ == "__main__":
    main()
