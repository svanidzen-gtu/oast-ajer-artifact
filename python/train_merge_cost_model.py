#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from oast.data_gen import generate_array
from oast.learned_model import train_cost_model
from run_experiments import make_monoid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--monoid", default="sparse_matrix")
    parser.add_argument("--distribution", default="hot_expensive")
    parser.add_argument("--n", type=int, default=192)
    parser.add_argument("--seed", type=int, default=20260507)
    args = parser.parse_args()
    monoid = make_monoid(args.monoid)
    values = generate_array(args.monoid, args.distribution, args.n, args.seed)
    summaries = [monoid.from_value(v) for v in values]
    model = train_cost_model(monoid, summaries, args.seed)
    out = ROOT / "data" / "results" / f"cost_model_{args.monoid}_{args.distribution}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
