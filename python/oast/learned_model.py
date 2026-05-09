from __future__ import annotations

import math
import random
import statistics
from time import perf_counter_ns
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from .monoids import Monoid


@dataclass
class LearnedCostModel:
    weights: List[float]
    feature_names: List[str]
    train_examples: int
    target: str = "estimated"

    def predict_log_cost(self, features: Sequence[float]) -> float:
        return sum(w * x for w, x in zip(self.weights, features))

    def predict_cost(self, features: Sequence[float]) -> float:
        return max(1.0, math.exp(self.predict_log_cost(features)) - 1.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights": self.weights,
            "feature_names": self.feature_names,
            "train_examples": self.train_examples,
            "target": self.target,
        }


FEATURE_NAMES = [
    "bias",
    "log_left_size",
    "log_right_size",
    "log_size_product",
    "log_estimated_operator_cost",
    "left_larger",
]


def pair_features(monoid: Monoid, left: Any, right: Any) -> List[float]:
    left_size = monoid.summary_size(left)
    right_size = monoid.summary_size(right)
    estimated = monoid.estimated_combine_cost(left, right)
    return [
        1.0,
        math.log1p(left_size),
        math.log1p(right_size),
        math.log1p(left_size * right_size),
        math.log1p(estimated),
        1.0 if left_size >= right_size else 0.0,
    ]


def train_cost_model(
    monoid: Monoid,
    summaries: Sequence[Any],
    seed: int,
    sample_count: int = 1600,
    epochs: int = 24,
    learning_rate: float = 0.035,
    use_measurements: bool = False,
) -> LearnedCostModel:
    rnd = random.Random(seed)
    if not summaries:
        return LearnedCostModel([0.0] * len(FEATURE_NAMES), FEATURE_NAMES, 0, "measured" if use_measurements else "estimated")

    raw_examples: List[Tuple[List[float], float, int]] = []
    n = len(summaries)
    for _ in range(sample_count):
        a = summaries[rnd.randrange(n)]
        b = summaries[rnd.randrange(n)]
        features = pair_features(monoid, a, b)
        estimated = monoid.estimated_combine_cost(a, b)
        if not use_measurements or monoid.name == "sum":
            measured_ns = 1
        else:
            start = perf_counter_ns()
            monoid.combine(a, b)
            measured_ns = max(1, perf_counter_ns() - start)
        raw_examples.append((features, estimated, measured_ns))

    ratios = [measured / max(1.0, estimated) for _, estimated, measured in raw_examples]
    baseline_ns_per_cost = max(1.0, statistics.median(ratios))
    examples: List[Tuple[List[float], float]] = []
    for features, estimated, measured_ns in raw_examples:
        if use_measurements and monoid.name != "sum":
            measured_cost = measured_ns / baseline_ns_per_cost
            target_cost = 0.35 * estimated + 0.65 * measured_cost
        else:
            target_cost = estimated
        examples.append((features, math.log1p(target_cost)))

    weights = [0.0] * len(FEATURE_NAMES)
    for _ in range(epochs):
        rnd.shuffle(examples)
        for features, target in examples:
            pred = sum(w * x for w, x in zip(weights, features))
            err = pred - target
            for i, x in enumerate(features):
                weights[i] -= learning_rate * err * x / len(features)
    return LearnedCostModel(weights, FEATURE_NAMES, len(examples), "measured" if use_measurements else "estimated")
