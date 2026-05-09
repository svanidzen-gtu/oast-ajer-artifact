#!/usr/bin/env python3
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data" / "results"
TABLE_DIR = ROOT / "outputs" / "tables"


def first_existing(*names: str) -> Path:
    for name in names:
        path = RESULT_DIR / name
        if path.exists():
            return path
    return RESULT_DIR / names[0]


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row: Dict[str, str], key: str) -> float:
    return float(row[key])


def scenario(row: Dict[str, str]) -> Tuple[str, str, str, str, str]:
    return (row["monoid"], row["distribution"], row["train_workload"], row["test_workload"], row["n"])


def label(key: Tuple[str, str, str, str, str]) -> str:
    m, d, tr, te, n = key
    w = te if tr == te else f"{tr}->{te}"
    return f"{m}/{d}/{w}/n={n}"


def mean(rows: Sequence[Dict[str, str]], key: str) -> float:
    return sum(f(r, key) for r in rows) / max(1, len(rows))


def sd(rows: Sequence[Dict[str, str]], key: str) -> float:
    return statistics.stdev([f(r, key) for r in rows]) if len(rows) > 1 else 0.0


def fmt(x: float) -> str:
    return f"{x:.2f}"


def fmt_pm(rows: Sequence[Dict[str, str]], key: str) -> str:
    return f"{mean(rows, key):.2f} +/- {sd(rows, key):.2f}"


def parse_query_count(value: str) -> float | None:
    if value == "no break-even":
        return None
    return float(value)


def break_even_text(build_ms: float, baseline_us: float, learned_us: float) -> str:
    delta = baseline_us - learned_us
    if delta <= 0:
        return "no break-even"
    return f"{build_ms * 1000.0 / delta:.0f}"


def write_md(path: Path, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def aggregate(path: Path) -> Dict[Tuple[str, str, str, str, str], Dict[str, List[Dict[str, str]]]]:
    by: Dict[Tuple[str, str, str, str, str], Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in read_csv(path):
        by[scenario(row)][row["layout"]].append(row)
    return by


def summary_table(path: Path, prefix: str) -> None:
    rows: List[List[str]] = []
    for key, layouts in sorted(aggregate(path).items()):
        if "balanced" not in layouts or "iterative" not in layouts:
            continue
        candidates = [name for name in layouts if name.startswith("oast") or name.startswith("operator_greedy")]
        best = min(candidates, key=lambda name: mean(layouts[name], "avg_query_us")) if candidates else "balanced"
        bal = mean(layouts["balanced"], "avg_query_us")
        itr = mean(layouts["iterative"], "avg_query_us")
        bst = mean(layouts[best], "avg_query_us")
        rows.append(
            [
                label(key),
                str(len({r["seed"] for r in layouts["balanced"]})),
                fmt_pm(layouts["balanced"], "avg_query_us"),
                fmt_pm(layouts["iterative"], "avg_query_us"),
                best,
                fmt_pm(layouts[best], "avg_query_us"),
                fmt(bal / bst),
                fmt(itr / bst),
                fmt(mean(layouts[best], "build_ms")),
                fmt(mean(layouts[best], "height")),
            ]
        )
    headers = ["Scenario", "Seeds", "Balanced us", "Iterative us", "Best OAST-style", "Best us", "B/Best", "Iter/Best", "Build ms", "Height"]
    write_md(TABLE_DIR / f"{prefix}_summary.md", headers, rows)
    with (TABLE_DIR / f"{prefix}_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def ablation_table(path: Path) -> None:
    rows: List[List[str]] = []
    wanted = [
        "balanced",
        "iterative",
        "operator_greedy_fast",
        "oast_fast",
        "oast_no_future",
        "oast_no_balance",
        "oast_fast_portfolio_no_shift",
        "oast_fast_portfolio",
        "candidate_midpoint",
        "candidate_quantiles",
        "candidate_workload",
        "candidate_heat",
        "candidate_complexity",
        "candidate_random",
        "candidate_all",
    ]
    for key, layouts in sorted(aggregate(path).items()):
        bal = mean(layouts["balanced"], "avg_query_us") if "balanced" in layouts else 0.0
        itr = mean(layouts["iterative"], "avg_query_us") if "iterative" in layouts else 0.0
        for name in wanted:
            if name not in layouts:
                continue
            avg = mean(layouts[name], "avg_query_us")
            rows.append(
                [
                    label(key),
                    name,
                    fmt_pm(layouts[name], "avg_query_us"),
                    fmt(mean(layouts[name], "build_ms")),
                    fmt(mean(layouts[name], "estimated_cost_per_query")),
                    fmt(mean(layouts[name], "combine_calls_per_query")),
                    fmt(bal / avg) if avg else "n/a",
                    fmt(itr / avg) if avg else "n/a",
                ]
            )
    headers = ["Scenario", "Layout/ablation", "Avg us", "Build ms", "Est. cost/q", "Combines/q", "B/layout", "Iter/layout"]
    write_md(TABLE_DIR / "v4_ablation_summary.md", headers, rows)
    write_csv(TABLE_DIR / "v4_ablation_summary.csv", headers, rows)


def alpha_table() -> None:
    combined: List[Dict[str, str]] = []
    for suffix in ("010", "020", "025", "033", "040"):
        combined.extend(read_csv(first_existing(f"alpha_{suffix}_results.csv", f"v4_alpha_{suffix}_results.csv")))
    by: Dict[Tuple[str, str, str, str, str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in combined:
        if row["layout"] in {"oast_fast", "oast_fast_portfolio"}:
            by[(*scenario(row), row["alpha"], row["layout"])].append(row)
    rows: List[List[str]] = []
    for key, group in sorted(by.items()):
        skey = key[:5]
        rows.append([label(skey), key[5], key[6], fmt_pm(group, "avg_query_us"), fmt(mean(group, "build_ms")), fmt(mean(group, "height")), fmt(mean(group, "memory_units"))])
    headers = ["Scenario", "alpha", "Layout", "Avg us", "Build ms", "Height", "Memory"]
    write_md(TABLE_DIR / "v4_alpha_summary.md", headers, rows)
    write_csv(TABLE_DIR / "v4_alpha_summary.csv", headers, rows)


def computed_validation_counts(row: Dict[str, str]) -> Tuple[str, str]:
    train_q = int(float(row["train_q"]))
    if "validation_q" in row and row.get("validation_q"):
        shifted = row.get("shifted_validation_probes", "")
        return row["validation_q"], shifted or "yes"
    stride = max(1, train_q // 180)
    train_validation = (train_q + stride - 1) // stride
    robust_prior = max(32, train_q // 8)
    short_validation = max(32, train_q // 10)
    long_validation = max(32, train_q // 10)
    shifted_validation = max(32, train_q // 10)
    total = train_validation + robust_prior + short_validation + long_validation + shifted_validation
    return str(total), str(shifted_validation)


def train_validation_table() -> None:
    paths = [
        RESULT_DIR / "journal_results.csv",
        RESULT_DIR / "medium_full_builder_results.csv",
        first_existing("key_study_results.csv", "v4_key_results.csv"),
        first_existing("larger_size_fast_layout_results.csv", "v4_large_results.csv"),
        first_existing("workload_shift_results.csv", "v4_shift_results.csv"),
    ]
    grouped: Dict[Tuple[str, str, str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for path in paths:
        if not path.exists():
            continue
        for row in read_csv(path):
            key = (path.name, row["monoid"], row["train_workload"], row["test_workload"], row["n"])
            grouped[key].append(row)
    rows: List[List[str]] = []
    profile_names = {
        "journal_results.csv": "primary small-scale evaluation",
        "medium_full_builder_results.csv": "medium-scale full-builder check",
        "v4_key_results.csv": "strengthened five-seed key study",
        "key_study_results.csv": "strengthened five-seed key study",
        "v4_large_results.csv": "larger-size fast-layout study",
        "larger_size_fast_layout_results.csv": "larger-size fast-layout study",
        "v4_shift_results.csv": "robustness and workload-shift study",
        "workload_shift_results.csv": "robustness and workload-shift study",
    }
    for key, group in sorted(grouped.items()):
        row = group[0]
        validation_q, shifted_probes = computed_validation_counts(row)
        rows.append(
            [
                profile_names.get(key[0], key[0]),
                row["monoid"],
                f"{row['train_workload']}->{row['test_workload']}",
                row["n"],
                str(len({r["seed"] for r in group})),
                row["train_q"],
                validation_q,
                row["test_q"],
                shifted_probes,
                "training queries and sampled summary pairs",
                "validation queries only",
                "test queries only",
            ]
        )
    headers = ["Profile", "Operator", "Workload", "n", "Seed count", "Train q", "Validation q", "Test q", "Shift probes", "Model fitting data", "Portfolio selection data", "Final reporting data"]
    write_md(TABLE_DIR / "v4_train_validation_test_summary.md", headers, rows)
    write_csv(TABLE_DIR / "v4_train_validation_test_summary.csv", headers, rows)


def correctness_summary() -> None:
    paths = sorted(RESULT_DIR.glob("v4_*correctness.csv")) + sorted(RESULT_DIR.glob("*_correctness.csv"))
    deduped = []
    seen_paths = set()
    for path in paths:
        if path not in seen_paths and path.name.startswith(("v4_", "key_study", "larger_size", "workload_shift", "medium_full_builder", "alpha_", "fast_layout")):
            deduped.append(path)
            seen_paths.add(path)
    paths = deduped
    rows: List[List[str]] = []
    names = {
        "v4_alpha_010_results_correctness.csv": "alpha 0.10 correctness",
        "v4_alpha_020_results_correctness.csv": "alpha 0.20 correctness",
        "v4_alpha_025_results_correctness.csv": "alpha 0.25 correctness",
        "v4_alpha_033_results_correctness.csv": "alpha 0.33 correctness",
        "v4_alpha_040_results_correctness.csv": "alpha 0.40 correctness",
        "v4_key_results_correctness.csv": "strengthened key correctness",
        "v4_large_results_correctness.csv": "larger-size fast-layout correctness",
        "v4_shift_results_correctness.csv": "robustness and shift correctness",
        "v4_supplemental_smoke_correctness.csv": "fast-layout smoke correctness",
        "key_study_results_correctness.csv": "strengthened key correctness",
        "larger_size_fast_layout_results_correctness.csv": "larger-size fast-layout correctness",
        "workload_shift_results_correctness.csv": "robustness and shift correctness",
        "medium_full_builder_correctness.csv": "medium-scale full-builder correctness",
    }
    for path in paths:
        data = read_csv(path)
        passed = sum(1 for row in data if row["correct"] == "1")
        rows.append([names.get(path.name, path.name), str(len(data)), str(passed), str(len(data) - passed)])
    headers = ["File", "Rows", "Passed", "Failed"]
    write_md(TABLE_DIR / "v4_correctness_summary.md", headers, rows)
    write_csv(TABLE_DIR / "v4_correctness_summary.csv", headers, rows)


def builder_support_table() -> None:
    rows = [
        [
            "Primary small-scale evaluation",
            "72, 96, 192, 288",
            "2",
            "1 after warm-up",
            "balanced, iterative, sqrt, frequency, hybrid, operator_greedy, learned, learned_runtime, learned_portfolio, Fenwick for sum, oracle_dp at n=72",
            "yes",
            "yes",
            "no",
            "Supports claims about full learned_runtime and learned_portfolio at small-scale sizes only.",
        ],
        [
            "Medium-scale full-builder check",
            "512",
            "3",
            "3 after warm-up",
            "balanced, iterative, sqrt, frequency, hybrid, operator_greedy, learned, learned_runtime, learned_portfolio",
            "yes",
            "yes",
            "no",
            "Checks selected n=512 full-builder behavior; it is not a production-scale portfolio claim.",
        ],
        [
            "Strengthened five-seed key study",
            "192",
            "5",
            "5 after warm-up",
            "balanced, iterative, operator_greedy_fast, oast_fast variants, candidate-source ablations, fast portfolio",
            "no",
            "no",
            "yes",
            "Supports mechanism plausibility and paired comparisons for a lower-overhead approximation.",
        ],
        [
            "Larger-size fast-layout study",
            "512, 1024",
            "3",
            "3 after warm-up",
            "balanced, iterative, operator_greedy_fast, oast_fast variants, fast portfolio",
            "no",
            "no",
            "yes",
            "Supports scale-direction evidence only; it does not prove full learned_portfolio production performance.",
        ],
        [
            "Robustness and workload-shift study",
            "192",
            "3",
            "3 after warm-up",
            "balanced, iterative, operator_greedy_fast, oast_fast variants, fast portfolio with and without shifted probes",
            "no",
            "no",
            "yes",
            "Supports failure-mode and fallback-selection evidence under distribution shift.",
        ],
        [
            "Oracle comparison",
            "72",
            "2",
            "1 after warm-up",
            "oracle_dp, balanced, operator_greedy, learned, learned_runtime, learned_portfolio",
            "yes",
            "yes",
            "no",
            "Checks whether learned heuristics move toward the dynamic-program optimum at small n.",
        ],
    ]
    headers = ["Experiment", "Sizes", "Seeds", "Repeats", "Layouts included", "Full learned_portfolio?", "learned_runtime?", "Fast-layout approximation?", "Claim supported"]
    write_md(TABLE_DIR / "builder_support_summary.md", headers, rows)
    write_csv(TABLE_DIR / "builder_support_summary.csv", headers, rows)


def shift_severity(train: str, test: str) -> str:
    if train == test:
        return "stable"
    if test == "hot_near":
        return "mild"
    if {train, test} in [{"hot", "uniform"}] or (train == "uniform" and test in {"trace", "hot"}):
        return "moderate"
    return "severe"


def shift_summary_table() -> None:
    rows: List[List[str]] = []
    for key, layouts in sorted(aggregate(first_existing("workload_shift_results.csv", "v4_shift_results.csv")).items()):
        monoid, distribution, train, test, n = key
        if "balanced" not in layouts or "iterative" not in layouts:
            continue
        oast_candidates = [name for name in layouts if name.startswith("oast") or name.startswith("operator_greedy")]
        best = min(oast_candidates, key=lambda name: mean(layouts[name], "avg_query_us"))
        bal = mean(layouts["balanced"], "avg_query_us")
        itr = mean(layouts["iterative"], "avg_query_us")
        learned = mean(layouts[best], "avg_query_us")
        all_choices = {"balanced": bal, "iterative": itr, best: learned}
        winner = min(all_choices, key=all_choices.get)
        portfolio = "yes" if "portfolio" in best and learned <= bal else "partial" if "portfolio" in best else "no"
        rows.append(
            [
                monoid,
                distribution,
                train,
                test,
                shift_severity(train, test),
                best,
                fmt(bal),
                fmt(itr),
                fmt(learned),
                winner,
                portfolio,
            ]
        )
    headers = ["Operator", "Distribution", "Train", "Test", "Severity", "Best OAST-style layout", "Balanced us", "Iterative us", "Learned us", "Winner", "Portfolio recovered?"]
    write_md(TABLE_DIR / "workload_shift_summary.md", headers, rows)
    write_csv(TABLE_DIR / "workload_shift_summary.csv", headers, rows)


def deployment_decision_table() -> None:
    rows = [
        ["Sum / invertible prefix operation", "Fenwick or domain-specific prefix structure", "Prefix structures dominate cheap invertible aggregation and remain the recommended sum baseline.", "sum control and Fenwick baseline"],
        ["Cheap or cache-friendly operator", "iterative segment tree", "Lower constants and compact array layout usually dominate learned split choices.", "primary small-scale evaluation"],
        ["Stable workload + expensive content-dependent merge + enough queries to amortize build", "learned_runtime or operator-aware layout", "Use when validation shows query savings and build cost is acceptable.", "primary small-scale and medium-scale full-builder checks"],
        ["Large stable batch where validation cost is acceptable", "learned_portfolio", "Use only when construction/validation cost can be amortized and test queries remain held out.", "amortization tables"],
        ["Small batch or frequent updates", "balanced or iterative", "Avoid build cost and stale layouts; update-heavy workloads are not optimized here.", "static-focused update scope"],
        ["Workload shift likely", "balanced/iterative fallback or robust validation/relayout", "Shift can erase or reverse learned-layout gains.", "robustness and workload-shift study"],
        ["Noncommutative associative operator", "OAST is valid only with left-to-right query execution", "Exactness relies on associativity plus order preservation, not commutativity.", "correctness section"],
    ]
    headers = ["Case", "Recommended structure/layout", "Reason", "Evidence source"]
    write_md(TABLE_DIR / "deployment_decision_table.md", headers, rows)
    write_csv(TABLE_DIR / "deployment_decision_table.csv", headers, rows)


def medium_full_builder_table() -> None:
    path = RESULT_DIR / "medium_full_builder_results.csv"
    headers = [
        "Scenario",
        "Seeds",
        "Balanced us",
        "Iterative us",
        "Operator greedy us",
        "learned_runtime us",
        "learned_portfolio us",
        "Best full builder",
        "Best us",
        "p95 us",
        "p99 us",
        "Combines/q",
        "Est. cost/q",
        "Build ms",
        "BE vs balanced",
        "BE vs iterative",
        "B/Best",
        "Iter/Best",
    ]
    rows: List[List[str]] = []
    if path.exists():
        for key, layouts in sorted(aggregate(path).items()):
            if "balanced" not in layouts or "iterative" not in layouts:
                continue
            candidates = [name for name in ("operator_greedy", "learned_runtime", "learned_portfolio") if name in layouts]
            if not candidates:
                continue
            best = min(candidates, key=lambda name: mean(layouts[name], "avg_query_us"))
            bal = mean(layouts["balanced"], "avg_query_us")
            itr = mean(layouts["iterative"], "avg_query_us")
            bst = mean(layouts[best], "avg_query_us")
            rows.append(
                [
                    label(key),
                    str(len({r["seed"] for r in layouts["balanced"]})),
                    fmt_pm(layouts["balanced"], "avg_query_us"),
                    fmt_pm(layouts["iterative"], "avg_query_us"),
                    fmt_pm(layouts["operator_greedy"], "avg_query_us") if "operator_greedy" in layouts else "n/a",
                    fmt_pm(layouts["learned_runtime"], "avg_query_us") if "learned_runtime" in layouts else "n/a",
                    fmt_pm(layouts["learned_portfolio"], "avg_query_us") if "learned_portfolio" in layouts else "n/a",
                    best,
                    fmt_pm(layouts[best], "avg_query_us"),
                    fmt_pm(layouts[best], "p95_query_us"),
                    fmt_pm(layouts[best], "p99_query_us"),
                    fmt(mean(layouts[best], "combine_calls_per_query")),
                    fmt(mean(layouts[best], "estimated_cost_per_query")),
                    fmt(mean(layouts[best], "build_ms")),
                    break_even_text(mean(layouts[best], "build_ms"), bal, bst),
                    break_even_text(mean(layouts[best], "build_ms"), itr, bst),
                    fmt(bal / bst),
                    fmt(itr / bst),
                ]
            )
    write_md(TABLE_DIR / "medium_full_builder_summary.md", headers, rows)
    write_csv(TABLE_DIR / "medium_full_builder_summary.csv", headers, rows)


def amortization_guidance_table() -> None:
    path = TABLE_DIR / "journal_amortization.csv"
    if not path.exists():
        return
    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in read_csv(path):
        grouped[(row["Scenario"], row["Layout"])].append(row)
    rows: List[List[str]] = []
    for (scenario_name, layout), group in sorted(grouped.items()):
        be_bal = [parse_query_count(r["Break-even vs balanced queries"]) for r in group]
        be_iter = [parse_query_count(r["Break-even vs iterative queries"]) for r in group]
        no_bal = sum(1 for x in be_bal if x is None)
        no_iter = sum(1 for x in be_iter if x is None)
        bal_vals = [x for x in be_bal if x is not None]
        iter_vals = [x for x in be_iter if x is not None]
        bal_text = "no break-even" if not bal_vals else f"{statistics.median(bal_vals):.0f}"
        iter_text = "no break-even" if not iter_vals else f"{statistics.median(iter_vals):.0f}"
        avoid = no_iter == len(group) or (iter_vals and statistics.median(iter_vals) > 1_000_000)
        recommendation = "avoid for small batches" if avoid else "use only above break-even"
        rows.append(
            [
                scenario_name,
                layout,
                bal_text,
                iter_text,
                f"{no_bal}/{len(group)}",
                f"{no_iter}/{len(group)}",
                recommendation,
            ]
        )
    headers = ["Scenario", "Layout", "Median break-even vs balanced", "Median break-even vs iterative", "No break-even vs balanced", "No break-even vs iterative", "Recommendation"]
    write_md(TABLE_DIR / "amortization_guidance.md", headers, rows)
    write_csv(TABLE_DIR / "amortization_guidance.csv", headers, rows)


def fallback_policy_table() -> None:
    rows = [
        ["Stable workload", "Recent query histogram matches validation histogram", "Keep selected learned or fast portfolio layout", "validation pass only", "works when validation winner remains fast"],
        ["Mild shift", "Histogram distance exceeds threshold but validation latency is not degraded", "Re-evaluate portfolio over balanced, iterative, and learned candidates", "one validation batch", "often chooses portfolio or iterative; not guaranteed"],
        ["Severe shift", "Histogram distance and recent latency both degrade", "Fallback to iterative or balanced and schedule relayout", "monitoring plus rebuild if enabled", "design sketch; online relayout is future work"],
    ]
    headers = ["Case", "Detection signal", "Policy action", "Overhead", "Evidence status"]
    write_md(TABLE_DIR / "fallback_policy_summary.md", headers, rows)
    write_csv(TABLE_DIR / "fallback_policy_summary.csv", headers, rows)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary_table(first_existing("key_study_results.csv", "v4_key_results.csv"), "v4_key")
    summary_table(first_existing("larger_size_fast_layout_results.csv", "v4_large_results.csv"), "v4_large")
    summary_table(first_existing("workload_shift_results.csv", "v4_shift_results.csv"), "v4_shift")
    ablation_table(first_existing("key_study_results.csv", "v4_key_results.csv"))
    alpha_table()
    train_validation_table()
    correctness_summary()
    builder_support_table()
    medium_full_builder_table()
    shift_summary_table()
    deployment_decision_table()
    amortization_guidance_table()
    fallback_policy_table()
    print(TABLE_DIR / "v4_key_summary.md")
    print(TABLE_DIR / "v4_large_summary.md")
    print(TABLE_DIR / "v4_ablation_summary.md")
    print(TABLE_DIR / "v4_alpha_summary.md")
    print(TABLE_DIR / "v4_train_validation_test_summary.md")


if __name__ == "__main__":
    main()
