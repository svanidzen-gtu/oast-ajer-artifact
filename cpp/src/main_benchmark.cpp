#include <iostream>
#include <numeric>
#include <vector>

#include "balanced_tree.hpp"
#include "benchmark.hpp"
#include "learned_layout.hpp"
#include "monoid.hpp"
#include "segment_tree_layout.hpp"
#include "workload.hpp"

int main() {
  using namespace oast;
  std::vector<long long> values(128);
  std::iota(values.begin(), values.end(), 1);
  auto workload = make_demo_queries(static_cast<int>(values.size()));

  SegmentTree<SumMonoid> balanced(
      SumMonoid{}, values, workload, balanced_split_policy<long long>, BalanceConstraint{0.25});
  SegmentTree<SumMonoid> frequency(
      SumMonoid{}, values, workload, workload_frequency_split_policy<long long>, BalanceConstraint{0.25});

  run_query_benchmark(balanced, workload, "balanced_sum");
  run_query_benchmark(frequency, workload, "frequency_sum");
  std::cout << "balanced_height=" << balanced.height() << "\n";
  std::cout << "frequency_height=" << frequency.height() << "\n";
  return 0;
}
