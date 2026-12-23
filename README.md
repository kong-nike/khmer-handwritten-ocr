# A Comparative Study of Deep Learning Architectures for Line-Level Bilingual Khmer–Latin Handwritten Text Recognition

Computer Vision Final Project — **Department of Computer Science, Institute of Digital Technology (IDT), CADT**

## Team & Models

| Member | Student ID | Role | Model / Approach |
| :--- | :--- | :--- | :--- |
| Lim Panha | `IDTB100344` | Team Leader | PARSeq (Permuted Autoregressive Sequence) |
| Lean Sokkong | `IDTB100317` | Team Member | Khmer-Handwritten-OCR (CRNN + BiLSTM + CTC) |
| Un Tithnarin | `IDTB100270` | Team Member | TrOCR (fine-tuned with `Thareah/khmer-handwriting`) |
| Leng Sokpunleu | `IDTB100315` | Team Member | PaddleOCR (recognition fine-tune) |
| Won Sreymey | `IDTB100155` | Team Member | Netra-OCR (zero-shot baseline + fine-tune) |

See [CV_PROJECT_OVERVIEW.md](CV_PROJECT_OVERVIEW.md) for full assignment details, dataset resources, deadlines, and grading rubric.

---

## Final Results (217-Line Untouched Class Test Set, NFC Normalized)

| Rank | Model | CER (%) | WER (%) | Exact (%) | Khmer CER (%) | Mixed CER (%) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | **TrOCR-Khmer (`gold_plus_ext`)** | **11.89** | **66.09** | **27.19** | **11.96** | **4.29** |
| 2 | **Netra-OCR Fine-Tuned (`gold_plus_ext`)** | **17.07** | 73.22 | 24.42 | 17.13 | 11.43 |
| 3 | **CRNN+BiLSTM+CTC (`gold_plus_ext`)** | **17.49** | 84.78 | 9.68 | 17.42 | 24.29 |
| 4 | **PARSeq (`gold_plus_ext`)** | **26.68** | 91.71 | 7.83 | 26.77 | 17.14 |
| 5 | **PaddleOCR-rec (`gold_plus_ext`)** | **42.54** | 94.99 | 1.84 | 42.62 | 34.29 |
| — | **Netra-OCR (zero-shot baseline)** | **50.92** | 155.88 | 1.38 | 50.81 | 62.86 |

*(Best run per model architecture. Test set breakdown: 215 Khmer-only lines, 2 mixed Khmer/Latin lines, 0 pure-Latin lines.)*

### Ablation: Class Dataset Only vs. Adding External Training Data

| Model | `gold_only` CER (%) | `gold_plus_ext` CER (%) | Improvement |
| :--- | ---: | ---: | :--- |
| **CRNN+BiLSTM+CTC** | 25.57 | **17.49** | **-8.08 pts** (31.6% relative) |
| **TrOCR-Khmer** | 12.68 | **11.89** | **-0.79 pts** (6.2% relative) |

*(External datasets were added to `train` **only**; `val` (194) and `test` (217) remained untouched.)*

- **Trained model weights:** [kong-nike/khmer-handwritten-ocr-models](https://huggingface.co/kong-nike/khmer-handwritten-ocr-models) (Hugging Face Hub — TrOCR-Khmer, Netra-OCR fine-tuned, CRNN+BiLSTM+CTC, PARSeq, PaddleOCR-rec)
- **See** [PROJECT_LOG.md](PROJECT_LOG.md) for full run notes and findings.

---

## Repository Structure

```text
├── configs/config.yaml                   # Central paths & normalization rules
├── src/
│   ├── text_utils.py                     # Unicode NFC normalization, U+200B removal, script tagging
│   ├── metrics.py                        # Exact CER/WER (overall + Khmer/Latin/mixed breakdown)
│   ├── prepare_data.py                   # Validates class splits & merges optional HF data into train only
│   ├── evaluate.py                       # Unified CLI evaluator for any model's predictions CSV
│   └── compare_models.py                 # Generates comparison table (CSV/MD) & bar chart
├── demo/app.py                           # Gradio demo app (upload line image -> recognized text)
├── paper/                                # Overleaf-ready ACET paper (main.tex, acet.sty, zip)
├── notebooks/
│   ├── 01_data_and_eval_colab.ipynb      # Shared Drive zip prep, eval, compare & demo (Colab)
│   ├── 02_baseline_compare_colab.ipynb   # Zero-shot baselines (Netra-OCR: 50.92% CER) & compare
│   ├── 03_crnn_bilstm_ctc_colab.ipynb    # Lean Sokkong — CRNN + BiLSTM + CTC (gold_only: 25.57% CER)
│   ├── 04_trocr_khmer_colab.ipynb        # Un Tithnarin — Khmer-pretrained TrOCR (khmerclipper)
│   ├── 05_parseq_khmer_colab.ipynb       # Lim Panha — PARSeq-style Transformer OCR
│   ├── 06_paddleocr_khmer_colab.ipynb    # Leng Sokpunleu — PaddleOCR rec fine-tune (det=False)
│   └── 07_netra_ocr_finetune_colab.ipynb # Won Sreymey — Netra-OCR beam=3 ablation & fine-tune starter
├── tests/test_pipeline.py                # Unit tests for normalization, metrics, and evaluation
├── data/                                 # Place downloaded class dataset here (gitignored)
└── results/                              # Model prediction CSVs & evaluation JSONs
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare & Validate the Class Dataset
Use the shared **`khmer_hw_ocr_v1.0_gold.zip`** from Google Drive (`Gold-Dataset-KHW`). Expected official split:
- `train`: **1,606 lines** (363 pages, 36 writers)
- `val`: **194 lines** (53 pages, 6 writers)
- `test`: **217 lines** (51 pages, 6 writers) — **NEVER train or tune on this split!**

On Google Colab, open `notebooks/01_data_and_eval_colab.ipynb` to unzip `khmer_hw_ocr_v1.0_gold.zip` to `/content/gold_data`, prepare manifests, and run `notebooks/02_baseline_compare_colab.ipynb` to benchmark zero-shot baselines (`Netra-OCR`, optional `mengheang/khmer-handwritten-ocr`).

```bash
python -m src.prepare_data \
  --train-csv data/class/train.csv \
  --val-csv data/class/val.csv \
  --test-csv data/class/test.csv \
  --out-dir data/prepared \
  --drop-empty-train
```

To optionally append public Khmer handwriting datasets **into `train` only**:
```bash
python -m src.prepare_data \
  --train-csv data/class/train.csv \
  --val-csv data/class/val.csv \
  --test-csv data/class/test.csv \
  --out-dir data/prepared_with_ext \
  --drop-empty-train \
  --add-thareah \
  --add-soyvitou
```

### 3. Evaluate Any Model on the 217-Line Test Set
Every team member exports their model's predictions as a CSV with columns `line_id,predicted_text` (or `line ID,predicted text`), then runs:
```bash
python -m src.evaluate \
  --gt data/prepared/test.csv \
  --pred results/<model>_preds.csv \
  --model-name "<Readable Model Name>"
```
This automatically applies **Unicode NFC normalization** (and removes `U+200B`) to both references and predictions before computing **CER (main metric)**, **WER**, exact match, per-script CER (`khmer`, `latin`, `mixed`), and top error examples.

### 4. Compare All Team Models
```bash
python -m src.compare_models --results-dir results --out-dir results/comparison
```
Outputs `model_comparison.csv`, `model_comparison.md`, and `model_comparison.png`.

### 5. Run the Demo App
Wire your best trained model inside `load_predictor()` in `demo/app.py`, then run:
```bash
python demo/app.py
```

### 6. Run Pipeline Tests
```bash
python -m unittest discover -s tests -v
```

---

## Google Drive Storage Layout (Colab)

All large model weights, checkpoints, predictions CSVs, and evaluation reports are saved persistently to Google Drive (leaving fast unzip/reads on `/content/gold_data`):

```text
/content/drive/MyDrive/CV_PROJECT_STORAGE/
├── models/                  # Trained weights & checkpoints per member
│   ├── netra_ocr/
│   ├── crnn_bilstm_ctc/
│   ├── trocr/
│   ├── parseq/
│   └── paddleocr/
├── results/                 # *_preds.csv, *_eval.json, and comparison charts
└── data_cache/              # Prepared manifests / optional external HF cache
```

## Important Rules
- **Keep the 217-line test set untouched** across all models and experiments.
- **External datasets go into `train` only** (never `val` or `test`).
- **Normalize to Unicode NFC** and strip `U+200B` before training and scoring.
- **Document exact data counts & cleaning steps** in the final 4–6 page ACET paper.

---

## Acknowledgment

The authors thank Dr. Ly Rottana and Mr. Him Soklong of the Department of Computer Science, Institute of Digital Technology, CADT, for guidance, dataset curation, and project supervision. We are also grateful to **Sokun Deny** for generously providing GPU compute resources used to run the full comparative experiments. Finally, we acknowledge all classmates who contributed handwritten pages and annotations to `khmer_hw_ocr_v1.0_gold`.
