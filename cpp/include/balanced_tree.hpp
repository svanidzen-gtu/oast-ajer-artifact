#pragma once

#include <vector>

#include "segment_tree_layout.hpp"

namespace oast {

template <typename Value>
int balanced_split_policy(
    int l,
    int r,
    const std::vector<Value>&,
    const std::vector<Query>&,
    BalanceConstraint balance) {
  return balance.clamp_split(l, r, (l + r) / 2);
}

}  // namespace oast
