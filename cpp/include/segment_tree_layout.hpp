#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "monoid.hpp"
#include "workload.hpp"

namespace oast {

struct BalanceConstraint {
  double alpha = 0.25;

  int clamp_split(int l, int r, int split) const {
    const int length = r - l + 1;
    const int min_left = std::max(1, static_cast<int>(std::ceil(alpha * length)));
    const int max_left = std::min(length - 1, static_cast<int>(std::floor((1.0 - alpha) * length)));
    const int lo = l + min_left - 1;
    const int hi = l + max_left - 1;
    return std::min(std::max(split, lo), hi);
  }
};

template <typename MonoidT>
class SegmentTree {
 public:
  using Summary = typename MonoidT::summary_type;
  using Value = typename MonoidT::value_type;
  using SplitPolicy = std::function<int(int, int, const std::vector<Value>&, const std::vector<Query>&, BalanceConstraint)>;

  SegmentTree(
      MonoidT monoid,
      std::vector<Value> values,
      std::vector<Query> workload,
      SplitPolicy split_policy,
      BalanceConstraint balance = {})
      : monoid_(std::move(monoid)),
        values_(std::move(values)),
        workload_(std::move(workload)),
        split_policy_(std::move(split_policy)),
        balance_(balance) {
    assert(!values_.empty());
    root_ = build(0, static_cast<int>(values_.size()) - 1);
  }

  Summary query(int l, int r, CombineStats* stats = nullptr) const {
    return query(root_.get(), l, r, stats);
  }

  const CombineStats& build_stats() const { return build_stats_; }
  int height() const { return root_->height; }

 private:
  struct Node {
    int l = 0;
    int r = 0;
    int split = -1;
    int height = 1;
    Summary summary;
    std::unique_ptr<Node> left;
    std::unique_ptr<Node> right;

    Node(int left_bound, int right_bound, Summary node_summary)
        : l(left_bound), r(right_bound), summary(std::move(node_summary)) {}
  };

  std::unique_ptr<Node> build(int l, int r) {
    if (l == r) {
      return std::make_unique<Node>(l, r, monoid_.from_value(values_[l]));
    }
    int split = split_policy_(l, r, values_, workload_, balance_);
    split = balance_.clamp_split(l, r, split);
    auto left = build(l, split);
    auto right = build(split + 1, r);
    Summary summary = monoid_.combine(left->summary, right->summary, &build_stats_);
    auto node = std::make_unique<Node>(l, r, std::move(summary));
    node->split = split;
    node->height = 1 + std::max(left->height, right->height);
    node->left = std::move(left);
    node->right = std::move(right);
    return node;
  }

  Summary query(const Node* node, int l, int r, CombineStats* stats) const {
    if (l <= node->l && node->r <= r) {
      return node->summary;
    }
    if (r <= node->split) {
      return query(node->left.get(), l, r, stats);
    }
    if (l > node->split) {
      return query(node->right.get(), l, r, stats);
    }
    Summary left = query(node->left.get(), l, node->split, stats);
    Summary right = query(node->right.get(), node->split + 1, r, stats);
    return monoid_.combine(left, right, stats);
  }

  MonoidT monoid_;
  std::vector<Value> values_;
  std::vector<Query> workload_;
  SplitPolicy split_policy_;
  BalanceConstraint balance_;
  CombineStats build_stats_;
  std::unique_ptr<Node> root_;
};

}  // namespace oast
