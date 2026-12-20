"""Aggregate multiple model evaluation JSONs into a comparison table and chart.

Usage:
    python -m src.compare_models --results-dir results --out-dir results/comparison
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_eval_reports(results_dir: Path) -> list[dict]:
    reports: list[dict] = []
    for path in sorted(results_dir.glob("*_eval.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_file"] = path.name
        reports.append(data)
    reports.sort(key=lambda r: r.get("cer", float("inf")))
    return reports


def build_rows(reports: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for r in reports:
        by_script = r.get("by_script", {})
        rows.append(
            {
                "Model": r.get("model_name", r["_file"]),
                "Lines": r.get("num_samples", 0),
                "CER (%)": round(r.get("cer", 0.0) * 100, 2),
                "WER (%)": round(r.get("wer", 0.0) * 100, 2),
                "Exact (%)": round(r.get("exact_match", 0.0) * 100, 2),
                "Khmer CER (%)": round(by_script["khmer"]["cer"] * 100, 2) if "khmer" in by_script else None,
                "Latin CER (%)": round(by_script["latin"]["cer"] * 100, 2) if "latin" in by_script else None,
                "Mixed CER (%)": round(by_script["mixed"]["cer"] * 100, 2) if "mixed" in by_script else None,
            }
        )
    return rows


def to_markdown_table(rows: list[dict]) -> str:
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        vals = [("-" if row[h] is None else str(row[h])) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def save_chart(rows: list[dict], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[INFO] matplotlib not installed; skipping comparison chart.")
        return

    labels = [r["Model"] for r in rows]
    cers = [r["CER (%)"] for r in rows]
    wers = [r["WER (%)"] for r in rows]

    x = range(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.8), 4.8))
    ax.bar([i - width / 2 for i in x], cers, width, label="CER (%)")
    ax.bar([i + width / 2 for i in x], wers, width, label="WER (%)")
    ax.set_ylabel("Error Rate (%) — Lower is Better")
    ax.set_title("Model Comparison on Class Test Set (Unicode NFC Normalized)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare evaluated OCR models.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Directory containing *_eval.json files.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/comparison"), help="Output directory for table & chart.")
    args = parser.parse_args()

    reports = load_eval_reports(args.results_dir)
    if not reports:
        print(f"No *_eval.json files found in {args.results_dir}.")
        return

    rows = build_rows(reports)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = args.out_dir / "model_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Markdown
    md_table = to_markdown_table(rows)
    md_path = args.out_dir / "model_comparison.md"
    md_path.write_text("# Model Comparison (217-Line Class Test Set)\n\n" + md_table + "\n", encoding="utf-8")

    # Chart
    chart_path = args.out_dir / "model_comparison.png"
    save_chart(rows, chart_path)

    print(md_table)
    print(f"\nSaved comparison outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()
