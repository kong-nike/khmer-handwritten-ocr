"""Unified evaluator for any OCR model's predictions on the 217-line test set.

Accepts a ground-truth CSV and a predictions CSV containing line IDs and
predicted text, aligns them by line ID, applies Unicode NFC normalization
(plus U+200B removal), and reports:
- Overall CER (main metric), WER, and exact-match rate
- Separate CER / WER for Khmer, Latin, and mixed lines
- Top error examples for qualitative error analysis in the paper

Usage:
    python -m src.evaluate \
        --gt data/prepared/test.csv \
        --pred results/netra_ocr_zeroshot_preds.csv \
        --model-name "Netra-OCR (zero-shot baseline)" \
        --out-json results/netra_ocr_zeroshot_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .metrics import evaluate_predictions


def _pick_column(fieldnames: list[str], candidates: list[str], label: str) -> str:
    lower_map = {c.lower().strip(): c for c in fieldnames}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(f"Could not find {label} column. Available columns: {fieldnames}")


def load_csv_map(path: Path, is_pred: bool) -> dict[str, dict]:
    records: dict[str, dict] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV or missing header: {path}")

        id_col = _pick_column(reader.fieldnames, ["line_id", "line ID", "id", "filename", "file_name"], "line ID")
        if is_pred:
            text_col = _pick_column(
                reader.fieldnames,
                ["predicted_text", "predicted text", "prediction", "pred", "text", "hyp"],
                "prediction text",
            )
            script_col = None
        else:
            text_col = _pick_column(
                reader.fieldnames,
                ["text", "label", "transcription", "ground_truth", "gt"],
                "ground-truth text",
            )
            script_col = None
            for cand in ("script", "script_tag", "language", "lang"):
                if cand in [c.lower().strip() for c in reader.fieldnames]:
                    script_col = _pick_column(reader.fieldnames, [cand], "script")
                    break

        for row in reader:
            lid = str(row[id_col]).strip()
            records[lid] = {
                "text": row.get(text_col, ""),
                "script": row.get(script_col) if script_col else None,
            }
    return records


def format_report(model_name: str, report: dict) -> str:
    lines = [
        f"=== Evaluation Report: {model_name} ===",
        f"Samples evaluated : {report['num_samples']}",
        f"Overall CER       : {report['cer'] * 100:.2f}%  (main metric)",
        f"Overall WER       : {report['wer'] * 100:.2f}%",
        f"Exact Match       : {report['exact_match'] * 100:.2f}%",
        "",
        "Per-script breakdown:",
        f"  {'Script':<8} {'Lines':>6} {'CER':>8} {'WER':>8} {'Exact':>8}",
        "  " + "-" * 42,
    ]
    for tag, m in report["by_script"].items():
        lines.append(
            f"  {tag:<8} {m['count']:>6} {m['cer'] * 100:>7.2f}% {m['wer'] * 100:>7.2f}% {m['exact_match'] * 100:>7.2f}%"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OCR predictions CSV on the test set.")
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth CSV (e.g., data/prepared/test.csv).")
    parser.add_argument("--pred", type=Path, required=True, help="Model predictions CSV (line_id, predicted_text).")
    parser.add_argument("--model-name", type=str, required=True, help="Readable model name for reports.")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON path (default: results/<slug>_eval.json).")
    parser.add_argument("--max-errors", type=int, default=15, help="Number of error examples to store.")
    parser.add_argument("--allow-missing", action="store_true", help="Score intersection instead of failing on missing IDs.")
    args = parser.parse_args()

    gt_map = load_csv_map(args.gt, is_pred=False)
    pred_map = load_csv_map(args.pred, is_pred=True)

    missing_ids = [lid for lid in gt_map if lid not in pred_map]
    if missing_ids and not args.allow_missing:
        raise ValueError(
            f"Predictions are missing {len(missing_ids)} ground-truth line IDs (e.g. {missing_ids[:5]}). "
            "Pass --allow-missing to evaluate only the matched subset."
        )

    matched_ids = [lid for lid in gt_map if lid in pred_map]
    references = [gt_map[lid]["text"] for lid in matched_ids]
    predictions = [pred_map[lid]["text"] for lid in matched_ids]
    scripts = [gt_map[lid]["script"] for lid in matched_ids]

    report = evaluate_predictions(
        references=references,
        predictions=predictions,
        scripts=scripts,
        line_ids=matched_ids,
        max_error_examples=args.max_errors,
    )
    report["model_name"] = args.model_name
    report["gt_file"] = str(args.gt)
    report["pred_file"] = str(args.pred)

    out_json = args.out_json
    if out_json is None:
        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.model_name.lower()).strip("_")
        out_json = Path("results") / f"{slug}_eval.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(format_report(args.model_name, report))
    print(f"\nSaved JSON report to: {out_json}")


if __name__ == "__main__":
    main()
