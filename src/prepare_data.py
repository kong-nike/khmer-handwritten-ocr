"""Validate, normalize, and prepare class (+ optional external) OCR datasets.

Rules enforced:
- Class test set (217 lines) and val set (194 lines) are NEVER augmented with
  external data. External datasets are ONLY added to the train manifest.
- All labels are normalized to Unicode NFC with U+200B removed.
- Script tags ('khmer', 'latin', 'mixed') are standardized or auto-detected.

Usage (class dataset only):
    python -m src.prepare_data --train-csv data/class/train.csv --val-csv data/class/val.csv --test-csv data/class/test.csv

Usage (with optional external Hugging Face datasets merged into train ONLY):
    python -m src.prepare_data --train-csv data/class/train.csv --val-csv data/class/val.csv --test-csv data/class/test.csv --add-thareah --add-soyvitou
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .text_utils import build_charset, canonical_script_tag, normalize_text

EXPECTED_COUNTS = {"train": 1606, "val": 194, "test": 217}


def _pick_column(fieldnames: list[str], candidates: list[str], label: str) -> str:
    lower_map = {c.lower().strip(): c for c in fieldnames}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(f"Could not find {label} column. Available columns: {fieldnames}")


def load_manifest(csv_path: Path, split_name: str, source_name: str = "class") -> list[dict]:
    """Read a CSV manifest with flexible column names and normalize text."""
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV or missing header: {csv_path}")

        id_col = _pick_column(reader.fieldnames, ["line_id", "line ID", "id", "filename", "file_name"], "line ID")
        img_col = _pick_column(
            reader.fieldnames, ["image_path", "image", "img_path", "path", "file_name", "filename"], "image path"
        )
        text_col = _pick_column(
            reader.fieldnames, ["text", "label", "transcription", "ground_truth", "gt"], "text/label"
        )
        script_col = None
        for cand in ("script", "script_tag", "language", "lang"):
            if cand in [c.lower().strip() for c in reader.fieldnames]:
                script_col = _pick_column(reader.fieldnames, [cand], "script")
                break

        for row in reader:
            raw_text = row.get(text_col, "")
            norm_text = normalize_text(raw_text)
            raw_script = row.get(script_col) if script_col else None
            raw_img_path = str(row[img_col]).strip()
            img_path = Path(raw_img_path)
            if not img_path.is_absolute():
                candidate = csv_path.parent / img_path
                if candidate.exists():
                    raw_img_path = str(candidate.resolve())
            rows.append(
                {
                    "line_id": str(row[id_col]).strip(),
                    "image_path": raw_img_path,
                    "text": norm_text,
                    "script": canonical_script_tag(raw_script, norm_text),
                    "source": source_name,
                    "split": split_name,
                }
            )
    return rows


def write_manifest(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["line_id", "image_path", "text", "script", "source", "split"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_external_hf_train(
    dataset_name: str,
    split: str,
    source_label: str,
    images_out_dir: Path,
    max_samples: int | None = None,
    seed: int = 42,
    val_ratio: float = 0.0,
) -> list[dict]:
    """Download a Hugging Face dataset split and save cropped PNGs + metadata."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` and `Pillow` first: pip install datasets Pillow"
        ) from exc

    ds = load_dataset(dataset_name, split=split)
    if val_ratio > 0:
        ds = ds.train_test_split(test_size=val_ratio, seed=seed)["train"]
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    images_out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for idx, ex in enumerate(ds):
        raw_text = ex.get("text") or ex.get("label") or ex.get("transcription") or ""
        norm_text = normalize_text(raw_text)
        if not norm_text:
            continue
        img = ex.get("image")
        if img is None:
            continue
        img_path = (images_out_dir / f"{source_label}_{idx:06d}.png").resolve()
        if not img_path.exists():
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            img.save(img_path)
        rows.append(
            {
                "line_id": f"{source_label}_{idx:06d}",
                "image_path": str(img_path),
                "text": norm_text,
                "script": canonical_script_tag(None, norm_text),
                "source": source_label,
                "split": "train",
            }
        )
    return rows


def summarize_split(name: str, rows: list[dict]) -> dict:
    scripts = Counter(r["script"] for r in rows)
    sources = Counter(r["source"] for r in rows)
    empty_labels = sum(1 for r in rows if not r["text"])
    expected = EXPECTED_COUNTS.get(name)
    return {
        "split": name,
        "count": len(rows),
        "expected_class_count": expected,
        "empty_labels": empty_labels,
        "scripts": dict(scripts),
        "sources": dict(sources),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & prepare Khmer OCR dataset manifests.")
    parser.add_argument("--train-csv", type=Path, required=True, help="Path to class train CSV.")
    parser.add_argument("--val-csv", type=Path, required=True, help="Path to class val CSV.")
    parser.add_argument("--test-csv", type=Path, required=True, help="Path to class test CSV (217 lines).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/prepared"), help="Output directory.")
    parser.add_argument("--drop-empty-train", action="store_true", help="Drop rows with empty labels in train only.")
    parser.add_argument("--add-thareah", action="store_true", help="Append Thareah/khmer-handwriting train split to train.")
    parser.add_argument("--add-soyvitou", action="store_true", help="Append SoyVitou 4.2k (90%% split) to train.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for external dataset splits.")
    args = parser.parse_args()

    train_rows = load_manifest(args.train_csv, "train", source_name="class")
    val_rows = load_manifest(args.val_csv, "val", source_name="class")
    test_rows = load_manifest(args.test_csv, "test", source_name="class")

    if len(test_rows) != EXPECTED_COUNTS["test"]:
        print(
            f"[WARNING] Class test set has {len(test_rows)} rows, expected {EXPECTED_COUNTS['test']}! "
            "Verify you are using the official untouched test split."
        )

    if args.drop_empty_train:
        before = len(train_rows)
        train_rows = [r for r in train_rows if r["text"]]
        print(f"Dropped {before - len(train_rows)} empty-label rows from train.")

    if args.add_thareah:
        print("Downloading Thareah/khmer-handwriting (train split ONLY)...")
        thareah_rows = export_external_hf_train(
            dataset_name="Thareah/khmer-handwriting",
            split="train",
            source_label="thareah_train",
            images_out_dir=args.out_dir / "external_images" / "thareah",
        )
        train_rows.extend(thareah_rows)
        print(f"Added {len(thareah_rows)} lines from Thareah/khmer-handwriting to train.")

    if args.add_soyvitou:
        print("Downloading SoyVitou/khmer-handwritten-dataset-4.2k (90% train split ONLY)...")
        soy_rows = export_external_hf_train(
            dataset_name="SoyVitou/khmer-handwritten-dataset-4.2k",
            split="train",
            source_label="soyvitou_4.2k",
            images_out_dir=args.out_dir / "external_images" / "soyvitou",
            seed=args.seed,
            val_ratio=0.1,
        )
        train_rows.extend(soy_rows)
        print(f"Added {len(soy_rows)} lines from SoyVitou 4.2k to train.")

    # Save cleaned manifests
    write_manifest(train_rows, args.out_dir / "train.csv")
    write_manifest(val_rows, args.out_dir / "val.csv")
    write_manifest(test_rows, args.out_dir / "test.csv")

    # Save full character set built from train (+ val/test NOT leaked into charset choice for strictness)
    charset = build_charset([r["text"] for r in train_rows], normalize=False)
    charset_path = args.out_dir / "charset.txt"
    charset_path.write_text("\n".join(charset), encoding="utf-8")

    # Save dataset summary report (helpful for paper Dataset section)
    summary = {
        "train": summarize_split("train", train_rows),
        "val": summarize_split("val", val_rows),
        "test": summarize_split("test", test_rows),
        "train_charset_size": len(charset),
    }
    summary_path = args.out_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nPrepared manifests written to: {args.out_dir}")
    print(f"  train: {len(train_rows)} lines | val: {len(val_rows)} lines | test: {len(test_rows)} lines")
    print(f"  train charset size: {len(charset)} chars -> {charset_path}")
    print(f"  summary JSON -> {summary_path}")


if __name__ == "__main__":
    main()
