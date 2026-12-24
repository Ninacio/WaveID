"""
Summarise evaluation CSV results by transform type.

Reports accuracy for the fingerprint ranking alone and, if the CSV has it, after the
audio check. CSVs from before the audio check was added still work.

Usage:
    python -m scripts.summarise_evaluation --input-csv "data/index/eval_results.csv"
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def _rate(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def _add(stats: dict[str, int], row: dict[str, str]) -> None:
    stats["n"] += 1
    stats["top1"] += int(row.get("hit_top1", "0") or 0)
    stats["topk"] += int(row.get("hit_topk", "0") or 0)
    stats["checked_top1"] += int(row.get("checked_top1", "0") or 0)
    stats["checked_topk"] += int(row.get("checked_topk", "0") or 0)


def _empty() -> dict[str, int]:
    return {"n": 0, "top1": 0, "topk": 0, "checked_top1": 0, "checked_topk": 0}


def _metrics(checked: bool) -> list[tuple[str, str]]:
    """(key, heading) of each metric to report."""
    metrics = [("top1", "Top-1"), ("topk", "Top-k")]
    if checked:
        metrics += [
            ("checked_top1", "Top-1 with audio check"),
            ("checked_topk", "Top-k with audio check"),
        ]
    return metrics


def _build_group_stats(
    rows: list[dict[str, str]],
    key_field: str,
) -> dict[str, dict[str, int]]:
    """Count up the total queries, top-1 hits, and top-k hits for each unique value of key_field."""
    grouped: dict[str, dict[str, int]] = defaultdict(_empty)
    for row in rows:
        key = row.get(key_field, "unknown")
        _add(grouped[key], row)
    return grouped


def _write_group_csv(
    output_path: Path,
    overall: dict[str, int],
    grouped: dict[str, dict[str, int]],
    key_name: str,
    checked: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        metrics = [key for key, _ in _metrics(checked)]
        fieldnames = [key_name, "n"]
        for key in metrics:
            fieldnames += [f"{key}_hits", f"{key}_rate"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name, stats in [("overall", overall), *sorted(grouped.items())]:
            row: dict[str, object] = {key_name: name, "n": stats["n"]}
            for key in metrics:
                row[f"{key}_hits"] = stats[key]
                row[f"{key}_rate"] = f"{_rate(stats[key], stats['n']):.6f}"
            writer.writerow(row)


def _print_line(name: str, stats: dict[str, int], checked: bool) -> None:
    n = stats["n"]
    parts = [
        f"{key}={stats[key]}/{n} ({_rate(stats[key], n):.2%})"
        for key, _ in _metrics(checked)
    ]
    print(f"{name}: n={n} " + " ".join(parts))


def _markdown_table(
    title: str, grouped: dict[str, dict[str, int]], checked: bool
) -> list[str]:
    metrics = _metrics(checked)
    lines = [
        "| " + " | ".join([title, "N", *(heading for _, heading in metrics)]) + " |",
        "| --- |" + " ---: |" * (len(metrics) + 1),
    ]
    for name, stats in sorted(grouped.items()):
        rates = [f"{_rate(stats[key], stats['n']):.2%}" for key, _ in metrics]
        lines.append("| " + " | ".join([name, str(stats["n"]), *rates]) + " |")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarise WaveID evaluation results.")
    parser.add_argument("--input-csv", required=True, help="Evaluation CSV path.")
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional path to save transform-grouped summary as CSV.",
    )
    parser.add_argument(
        "--severity-output-csv",
        default=None,
        help="Optional path to save transform+severity summary as CSV.",
    )
    parser.add_argument(
        "--report-md",
        default=None,
        help="Optional path to save a markdown report.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    if not input_path.exists():
        print(f"Input CSV not found: {input_path}")
        return 1

    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = list(csv.DictReader(handle))

    if not reader:
        print("No rows found in input CSV.")
        return 1

    checked = "checked_top1" in reader[0]
    grouped = _build_group_stats(reader, "transform")
    severity_rows: list[dict[str, str]] = []
    overall = _empty()
    for row in reader:
        _add(overall, row)
        transform = row.get("transform", "unknown")
        severity = row.get("severity", "unknown")
        severity_rows.append(
            {
                **row,
                "transform_severity": f"{transform}:{severity}",
            }
        )
    severity_grouped = _build_group_stats(severity_rows, "transform_severity")

    print("Evaluation Summary")
    print("------------------")
    _print_line("overall", overall, checked)
    print("")
    print("By transform:")
    for transform in sorted(grouped):
        _print_line(f"- {transform}", grouped[transform], checked)

    if args.output_csv:
        output_path = Path(args.output_csv)
        _write_group_csv(output_path, overall, grouped, "transform", checked)
        print("")
        print(f"Saved grouped summary CSV: {output_path}")

    if args.severity_output_csv:
        severity_path = Path(args.severity_output_csv)
        _write_group_csv(severity_path, overall, severity_grouped, "transform_severity", checked)
        print(f"Saved severity summary CSV: {severity_path}")

    if args.report_md:
        report_path = Path(args.report_md)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        n = overall["n"]
        lines = ["# Evaluation Summary Report", "", f"- Overall samples: {n}"]
        for key, heading in _metrics(checked):
            lines.append(
                f"- {heading} accuracy: {_rate(overall[key], n):.2%} ({overall[key]}/{n})"
            )
        lines += ["", "## By Transform", ""]
        lines += _markdown_table("Transform", grouped, checked)
        lines += ["", "## By Transform Severity", ""]
        lines += _markdown_table("Transform:Severity", severity_grouped, checked)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved markdown report: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
