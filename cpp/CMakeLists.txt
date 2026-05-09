cmake_minimum_required(VERSION 3.20)
project(operator_aware_segment_tree LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(oast_benchmark
  src/main_benchmark.cpp
  src/balanced_tree.cpp
  src/weight_balanced_tree.cpp
  src/learned_split_tree.cpp
  src/oracle_dp_tree.cpp
  src/monoid_sum.cpp
  src/monoid_sparse_matrix.cpp
  src/monoid_function_composition.cpp
  src/monoid_frequency_map.cpp
  src/profiler.cpp
)

target_include_directories(oast_benchmark PRIVATE include)
