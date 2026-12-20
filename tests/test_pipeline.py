"""Unit tests for the shared Khmer OCR pipeline (no GPU or downloads required)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.metrics import compute_cer, compute_wer, evaluate_predictions
from src.text_utils import build_charset, canonical_script_tag, detect_script, normalize_text


class TestTextUtils(unittest.TestCase):
    def test_removes_zwsp_and_collapses_whitespace(self) -> None:
        raw = "  សួស្តី\u200b   ពិភពលោក \ufeff "
        self.assertEqual(normalize_text(raw), "សួស្តី ពិភពលោក")

    def test_detect_script(self) -> None:
        self.assertEqual(detect_script("សួស្តី"), "khmer")
        self.assertEqual(detect_script("Hello World"), "latin")
        self.assertEqual(detect_script("សួស្តី CADT 2026"), "mixed")
        self.assertEqual(detect_script("12345"), "other")

    def test_canonical_script_tag(self) -> None:
        self.assertEqual(canonical_script_tag("KM", "hello"), "khmer")
        self.assertEqual(canonical_script_tag("English", "សួស្តី"), "latin")
        self.assertEqual(canonical_script_tag(None, "សួស្តី AI"), "mixed")

    def test_build_charset(self) -> None:
        chars = build_charset(["ab\u200b", "bc"])
        self.assertEqual(chars, ["a", "b", "c"])


class TestMetrics(unittest.TestCase):
    def test_exact_match_ignores_zwsp(self) -> None:
        refs = ["សួស្តី កម្ពុជា"]
        preds = ["សួស្តី\u200b  កម្ពុជា"]
        self.assertEqual(compute_cer(refs, preds), 0.0)
        self.assertEqual(compute_wer(refs, preds), 0.0)

    def test_cer_and_wer_known_values(self) -> None:
        refs = ["hello world"]
        preds = ["helo world"]
        # 1 deletion out of 11 chars
        self.assertAlmostEqual(compute_cer(refs, preds), 1 / 11, places=6)
        # 1 word substitution out of 2 words
        self.assertAlmostEqual(compute_wer(refs, preds), 0.5, places=6)

    def test_evaluate_predictions_breakdown(self) -> None:
        refs = ["សួស្តី", "hello", "សួស្តី AI"]
        preds = ["សួស្តី", "hella", "សួស្តី AI"]
        res = evaluate_predictions(refs, preds, line_ids=["1", "2", "3"])
        self.assertEqual(res["num_samples"], 3)
        self.assertEqual(res["by_script"]["khmer"]["cer"], 0.0)
        self.assertAlmostEqual(res["by_script"]["latin"]["cer"], 0.2, places=6)
        self.assertEqual(res["by_script"]["mixed"]["cer"], 0.0)
        self.assertEqual(len(res["error_examples"]), 1)
        self.assertEqual(res["error_examples"][0]["line_id"], "2")


class TestEndToEndCLI(unittest.TestCase):
    def test_prepare_evaluate_compare_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            gt_path = tmp_path / "test.csv"
            pred_a = tmp_path / "model_a_preds.csv"
            pred_b = tmp_path / "model_b_preds.csv"
            results_dir = tmp_path / "results"
            results_dir.mkdir()

            with gt_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["line_id", "image_path", "text", "script"])
                w.writerow(["l1", "img1.png", "សួស្តី\u200b", "khmer"])
                w.writerow(["l2", "img2.png", "hello world", "latin"])
                w.writerow(["l3", "img3.png", "រៀន CV", "mixed"])

            with pred_a.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["line ID", "predicted text"])
                w.writerow(["l1", "សួស្តី"])
                w.writerow(["l2", "hello world"])
                w.writerow(["l3", "រៀន CV"])

            with pred_b.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["line_id", "predicted_text"])
                w.writerow(["l1", "សួស្តី"])
                w.writerow(["l2", "helo word"])
                w.writerow(["l3", "រៀន AI"])

            # Evaluate both
            for name, pred_file, out_name in [
                ("Model A", pred_a, "model_a_eval.json"),
                ("Model B", pred_b, "model_b_eval.json"),
            ]:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "src.evaluate",
                        "--gt",
                        str(gt_path),
                        "--pred",
                        str(pred_file),
                        "--model-name",
                        name,
                        "--out-json",
                        str(results_dir / out_name),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn(name, proc.stdout)

            data_a = json.loads((results_dir / "model_a_eval.json").read_text(encoding="utf-8"))
            self.assertEqual(data_a["cer"], 0.0)

            # Compare models
            comp_dir = results_dir / "comparison"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.compare_models",
                    "--results-dir",
                    str(results_dir),
                    "--out-dir",
                    str(comp_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue((comp_dir / "model_comparison.csv").exists())
            self.assertTrue((comp_dir / "model_comparison.md").exists())


if __name__ == "__main__":
    unittest.main()
