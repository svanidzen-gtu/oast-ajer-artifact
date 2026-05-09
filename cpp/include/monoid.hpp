#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace oast {

struct CombineStats {
  std::int64_t combine_calls = 0;
  double estimated_cost = 0.0;
  std::int64_t measured_ns = 0;
  std::int64_t bytes_touched = 0;

  void add(double estimate, std::int64_t ns, std::int64_t bytes) {
    ++combine_calls;
    estimated_cost += estimate;
    measured_ns += ns;
    bytes_touched += bytes;
  }
};

template <typename Summary, typename Value>
struct Monoid {
  using summary_type = Summary;
  using value_type = Value;

  Summary from_value(const Value& value) const;
  Summary combine_raw(const Summary& left, const Summary& right) const;
  Summary identity() const;
  std::size_t summary_size(const Summary& summary) const;
  double estimated_combine_cost(const Summary& left, const Summary& right) const;

  Summary combine(const Summary& left, const Summary& right, CombineStats* stats = nullptr) const {
    if (stats == nullptr) {
      return combine_raw(left, right);
    }
    const auto estimate = estimated_combine_cost(left, right);
    const auto bytes = static_cast<std::int64_t>(8 * (summary_size(left) + summary_size(right)));
    const auto start = std::chrono::steady_clock::now();
    Summary out = combine_raw(left, right);
    const auto end = std::chrono::steady_clock::now();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    stats->add(estimate, ns, bytes);
    return out;
  }
};

struct SumMonoid {
  using summary_type = long long;
  using value_type = long long;

  long long from_value(const long long& value) const { return value; }
  long long identity() const { return 0; }
  long long combine_raw(const long long& left, const long long& right) const { return left + right; }
  std::size_t summary_size(const long long&) const { return 1; }
  double estimated_combine_cost(const long long&, const long long&) const { return 1.0; }

  long long combine(const long long& left, const long long& right, CombineStats* stats = nullptr) const {
    if (stats != nullptr) {
      stats->add(1.0, 0, 16);
    }
    return left + right;
  }
};

}  // namespace oast
