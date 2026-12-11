#!/usr/bin/env python3
"""Turn criterion's JSON results (target/criterion) into Markdown tables.

Each table has one row per input and one column per implementation, showing median
throughput in GiB/s; the fastest in each row is bold.

Usage: python3 scripts/bench_report.py [--filter REGEX] [target/criterion]
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def load(root: Path):
    """{group: {row: {column: GiB/s}}} plus first-seen column and row order per group."""
    results = defaultdict(lambda: defaultdict(dict))
    columns = defaultdict(list)
    rows = defaultdict(list)
    for bench in sorted(root.glob("**/new/benchmark.json")):
        meta = json.loads(bench.read_text())
        estimates = json.loads((bench.parent / "estimates.json").read_text())
        throughput = meta.get("throughput") or {}
        size = throughput.get("Bytes")
        if size is None:
            continue
        median_ns = estimates["median"]["point_estimate"]
        gib_s = size / median_ns * 1e9 / 2**30
        group, column, row = meta["group_id"], meta["function_id"], meta["value_str"]
        results[group][row][column] = gib_s
        if column not in columns[group]:
            columns[group].append(column)
        if row not in rows[group]:
            rows[group].append(row)
    return results, columns, rows


def row_key(row: str):
    """Sort numeric sizes numerically, other labels as given."""
    return (0, int(row), "") if row.isdigit() else (1, 0, row)


def human_size(row: str, units: str) -> str:
    if not row.isdigit():
        return row
    n = int(row)
    for suffix, scale in (("Mi", 2**20), ("Ki", 2**10)):
        if n >= scale and n % scale == 0:
            return f"{n // scale} {suffix}{units}"
    return f"{n} {units}"


def table(group, results, columns, rows):
    units = "units" if group.startswith("utf16") else "B"
    order = sorted(rows, key=row_key) if all(r.isdigit() for r in rows) else rows
    out = [f"| input | " + " | ".join(columns) + " |"]
    out.append("|---|" + "---:|" * len(columns))
    for row in order:
        values = results[row]
        best = max(values.values())
        cells = []
        for column in columns:
            v = values.get(column)
            if v is None:
                cells.append("–")
                continue
            text = f"{v:.2f}" if v < 100 else f"{v:.0f}"
            cells.append(f"**{text}**" if v >= best * 0.995 else text)
        out.append(f"| {human_size(row, units)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="target/criterion")
    parser.add_argument("--filter", default=".*", help="regex on group names")
    args = parser.parse_args()
    results, columns, rows = load(Path(args.root))
    if not results:
        sys.exit(f"no criterion results under {args.root}")
    pattern = re.compile(args.filter)
    for group in sorted(results):
        if pattern.search(group):
            print(f"#### `{group}` (GiB/s, higher is better)\n")
            print(table(group, results[group], columns[group], rows[group]))
            print()


if __name__ == "__main__":
    main()
