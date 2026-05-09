#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"

"${PYTHON_BIN}" python/run_experiments.py \
  --preset smoke \
  --seed 20260507 \
  --timing-repeats 2 \
  --warmup-runs 1 \
  --results-file smoke_repeated_results.csv \
  --correctness-file smoke_repeated_correctness.csv

"${PYTHON_BIN}" python/run_experiments.py \
  --preset canonical \
  --seed 20260507 \
  --results-file results.csv \
  --correctness-file correctness.csv

"${PYTHON_BIN}" python/run_experiments.py \
  --preset journal \
  --seeds 20260507,20260608 \
  --results-file journal_results.csv \
  --correctness-file journal_correctness.csv

"${PYTHON_BIN}" python/run_experiments.py \
  --preset medium_full_builder \
  --seeds 20260507,20260608,20260709 \
  --timing-repeats 3 \
  --warmup-runs 1 \
  --results-file medium_full_builder_results.csv \
  --correctness-file medium_full_builder_correctness.csv

"${PYTHON_BIN}" python/analyze_results.py \
  --results-file results.csv \
  --correctness-file correctness.csv

"${PYTHON_BIN}" python/analyze_results.py \
  --results-file journal_results.csv \
  --correctness-file journal_correctness.csv \
  --prefix journal_

"${PYTHON_BIN}" python/statistical_tests.py \
  --results-file journal_results.csv \
  --out-prefix journal_

"${PYTHON_BIN}" python/amortization_analysis.py \
  --results-file journal_results.csv \
  --out-prefix journal_

"${PYTHON_BIN}" python/amortization_analysis.py \
  --results-file medium_full_builder_results.csv \
  --out-prefix medium_full_builder_

"${PYTHON_BIN}" python/fast_layout_experiments.py \
  --profile key \
  --seeds 20260507,20260608,20260709,20260810,20260911 \
  --timing-repeats 5 \
  --warmup-runs 1 \
  --out key_study_results.csv

"${PYTHON_BIN}" python/fast_layout_experiments.py \
  --profile large \
  --seeds 20260507,20260608,20260709 \
  --timing-repeats 3 \
  --warmup-runs 1 \
  --out larger_size_fast_layout_results.csv

"${PYTHON_BIN}" python/fast_layout_experiments.py \
  --profile shift \
  --seeds 20260507,20260608,20260709 \
  --timing-repeats 3 \
  --warmup-runs 1 \
  --out workload_shift_results.csv

for alpha_spec in 0.10:010 0.20:020 0.25:025 0.33:033 0.40:040; do
  alpha="${alpha_spec%%:*}"
  suffix="${alpha_spec##*:}"
  "${PYTHON_BIN}" python/fast_layout_experiments.py \
    --profile alpha \
    --alpha "${alpha}" \
    --seeds 20260507,20260608,20260709 \
    --timing-repeats 2 \
    --warmup-runs 1 \
    --out "alpha_${suffix}_results.csv"
done

"${PYTHON_BIN}" python/analyze_fast_layout_results.py

"${PYTHON_BIN}" python/statistical_tests.py \
  --results-file key_study_results.csv \
  --out-prefix key_study_

"${PYTHON_BIN}" python/plot_results.py
"${PYTHON_BIN}" scripts/check_correctness.py
