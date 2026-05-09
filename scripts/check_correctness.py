#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data" / "results"


def row_failed(row: dict[str, str]) -> bool:
    if row.get("correct", "1").strip() == "0":
        return True
    if row.get("passed", "true").strip().lower() == "false":
        return True
    if row.get("status", "").strip().upper() == "FAIL":
        return True
    return any(value.strip().upper() == "FAIL" for value in row.values())


def main() -> None:
    failures: list[tuple[str, int]] = []
    files = sorted(RESULT_DIR.glob("*correctness*.csv"))
    for path in files:
        with path.open(newline="", encoding="utf-8") as f:
            for line_no, row in enumerate(csv.DictReader(f), start=2):
                if row_failed(row):
                    failures.append((str(path.relative_to(ROOT)), line_no))
    print(f"correctness_files={len(files)}")
    print(f"failures={len(failures)}")
    for path, line_no in failures[:20]:
        print(f"{path}:{line_no}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
