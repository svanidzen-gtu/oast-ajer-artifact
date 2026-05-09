# Operator-Aware Layout Selection for Exact Segment Trees

This is the code-only artifact for **"Operator-Aware Layout
Selection for Exact Segment Trees Under Nonuniform Merge Costs"**.

The artifact implements Operator-Aware Segment Tree layout selection (OAST) for
exact range queries over associative monoids. OAST changes only the segment-tree
layout and split points. It does not approximate query answers, change the
associative operator, or relax left-to-right execution for noncommutative
monoids.

## Repository Scope

Included:

- Python benchmark implementation and experiment drivers in `python/`.
- Core OAST package in `python/oast/`.
- C++ demonstration path in `cpp/`.
- Correctness checker and reproduction helper scripts in `scripts/`.
- Empty output directories for generated arrays, workloads, results, tables,
  and figures.
- Citation metadata in `CITATION.cff` and `.zenodo.json`.

Excluded:

- Manuscript DOCX/PDF/LaTeX files.
- Generated benchmark CSVs and plots.
- Internal revision notes and formatting artifacts.

Generated files are intentionally ignored by Git. Running the experiments will
populate `data/arrays/`, `data/workloads/`, `data/results/`,
`outputs/tables/`, `outputs/figures/`, and `outputs/notes/`.

## Requirements

The benchmark code uses the Python standard library only. Python 3.12 or newer
is recommended; the reported experiments were run in a Python 3.14 workspace.

```bash
python3 -m pip install -r requirements.txt
```

The C++ demo requires a C++20 compiler.

## Quick Smoke Test

```bash
python3 python/run_experiments.py --preset smoke --seed 20260507 \
  --timing-repeats 1 --warmup-runs 0 \
  --results-file smoke_results.csv \
  --correctness-file smoke_correctness.csv

python3 scripts/check_correctness.py
```

Expected correctness output:

```text
correctness_files=1
failures=0
```

## Main Reproduction Commands

Primary small-scale full-builder evaluation:

```bash
python3 python/run_experiments.py --preset journal \
  --seeds 20260507,20260608 \
  --results-file journal_results.csv \
  --correctness-file journal_correctness.csv
```

Medium-scale full-builder check:

```bash
python3 python/run_experiments.py --preset medium_full_builder \
  --seeds 20260507,20260608,20260709 \
  --timing-repeats 3 --warmup-runs 1 \
  --results-file medium_full_builder_results.csv \
  --correctness-file medium_full_builder_correctness.csv
```

Strengthened five-seed fast-layout key study:

```bash
python3 python/fast_layout_experiments.py --profile key \
  --seeds 20260507,20260608,20260709,20260810,20260911 \
  --timing-repeats 5 --warmup-runs 1 \
  --out key_study_results.csv
```

Larger-size fast-layout study:

```bash
python3 python/fast_layout_experiments.py --profile large \
  --seeds 20260507,20260608,20260709 \
  --timing-repeats 3 --warmup-runs 1 \
  --out larger_size_fast_layout_results.csv
```

Robustness and workload-shift study:

```bash
python3 python/fast_layout_experiments.py --profile shift \
  --seeds 20260507,20260608,20260709 \
  --timing-repeats 3 --warmup-runs 1 \
  --out workload_shift_results.csv
```

Alpha sweep:

```bash
for alpha_spec in 0.10:010 0.20:020 0.25:025 0.33:033 0.40:040; do
  alpha="${alpha_spec%%:*}"
  suffix="${alpha_spec##*:}"
  python3 python/fast_layout_experiments.py --profile alpha \
    --alpha "${alpha}" \
    --seeds 20260507,20260608,20260709 \
    --timing-repeats 2 --warmup-runs 1 \
    --out "alpha_${suffix}_results.csv"
done
```

One-command code-artifact reproduction:

```bash
scripts/regenerate_experiments.sh
```

This script regenerates benchmark CSVs, analysis tables, plots, and correctness
checks.

## Analysis Commands

```bash
python3 python/analyze_results.py --results-file journal_results.csv \
  --correctness-file journal_correctness.csv --prefix journal_

python3 python/statistical_tests.py --results-file journal_results.csv \
  --out-prefix journal_

python3 python/amortization_analysis.py --results-file journal_results.csv \
  --out-prefix journal_

python3 python/analyze_fast_layout_results.py
python3 python/plot_results.py
python3 scripts/check_correctness.py
```

## C++ Demonstration

The C++ code is a demonstration path, not the full experimental engine.

```bash
c++ -std=c++20 -O2 -Icpp/include cpp/src/main_benchmark.cpp -o /tmp/oast_cpp_demo
/tmp/oast_cpp_demo
```

## Evidence Boundary

The code supports the following evidence boundary:

- Full OAST-family builders (`learned_runtime`, `learned_portfolio`) were
  evaluated at small scale and in selected `n = 512` checks.
- Larger `n = 512` and `n = 1024` experiments use a lower-overhead fast-layout
  path and should be interpreted as mechanism and scale-direction evidence.
- OAST is not a universal replacement for balanced, iterative, Fenwick, or
  domain-specific structures.
- Fenwick remains the recommended baseline for ordinary prefix-invertible sum.
- Workload shift and build-cost amortization are deployment constraints.

## Citation

If you use this artifact, cite the associated manuscript and this software artifact. The target
GitHub repository name used in the metadata is:

```text
https://github.com/svanidzen-gtu/oast-ajer-artifact
```

If you publish under a different repository name, update `CITATION.cff`,
`.zenodo.json`, and this README before release.
