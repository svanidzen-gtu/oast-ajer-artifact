#pragma once

#include <vector>

namespace oast {

struct Query {
  int l = 0;
  int r = 0;
};

struct PointUpdate {
  int index = 0;
  long long replacement = 0;
};

inline std::vector<Query> make_demo_queries(int n) {
  std::vector<Query> queries;
  for (int i = 0; i < n; i += 3) {
    const int r = std::min(n - 1, i + n / 5);
    queries.push_back({i, r});
  }
  return queries;
}

}  // namespace oast
