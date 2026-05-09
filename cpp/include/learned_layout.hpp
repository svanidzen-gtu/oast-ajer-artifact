#pragma once

#include <algorithm>
#include <vector>

#include "segment_tree_layout.hpp"

namespace oast {

template <typename Value>
int workload_frequency_split_policy(
    int l,
    int r,
    const std::vector<Value>&,
    const std::vector<Query>& workload,
    BalanceConstraint balance) {
  const int lo = balance.clamp_split(l, r, l);
  const int hi = balance.clamp_split(l, r, r - 1);
  std::vector<double> heat(r - l + 1, 0.0);
  for (const auto& q : workload) {
    const int a = std::max(l, q.l);
    const int b = std::min(r, q.r);
    for (int i = a; i <= b; ++i) {
      heat[i - l] += 1.0;
    }
  }
  double total = 0.0;
  for (double x : heat) total += x;
  if (total <= 0.0) return balance.clamp_split(l, r, (l + r) / 2);
  double running = 0.0;
  for (int s = l; s < r; ++s) {
    running += heat[s - l];
    if (running >= total / 2.0) {
      return std::min(std::max(s, lo), hi);
    }
  }
  return balance.clamp_split(l, r, (l + r) / 2);
}

template <typename Value>
int operator_greedy_split_policy(
    int l,
    int r,
    const std::vector<Value>&,
    const std::vector<Query>&,
    BalanceConstraint balance) {
  // The full research implementation lives in Python; this C++ prototype keeps
  // the same extension point and applies a balance-constrained off-center split.
  const int length = r - l + 1;
  return balance.clamp_split(l, r, l + (2 * length) / 5);
}

}  // namespace oast
