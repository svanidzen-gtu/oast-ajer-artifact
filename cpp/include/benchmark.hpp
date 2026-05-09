#pragma once

#include <iostream>
#include <vector>

#include "cost_profiler.hpp"
#include "monoid.hpp"
#include "workload.hpp"

namespace oast {

template <typename Tree>
void run_query_benchmark(const Tree& tree, const std::vector<Query>& queries, const char* label) {
  CombineStats stats;
  const auto ns = time_ns([&] {
    for (const auto& q : queries) {
      (void)tree.query(q.l, q.r, &stats);
    }
  });
  std::cout << label << ",queries=" << queries.size()
            << ",total_ns=" << ns
            << ",combine_calls=" << stats.combine_calls
            << ",estimated_cost=" << stats.estimated_cost << "\n";
}

}  // namespace oast
