# Project Progress Log — Khmer Handwritten OCR

> **Last Updated:** 2026-12-20  
> **GitHub Repo:** https://github.com/kong-nike/khmer-handwritten-ocr (`main`)  
> **Hugging Face Weights:** https://huggingface.co/kong-nike/khmer-handwritten-ocr-models  
> **Colab Persistent Storage (5 TB Drive):** `/content/drive/MyDrive/CV_PROJECT_STORAGE/`  
> **Submission Deadline:** **20 December 2026** | **Presentations:** G06–G10 (21 Dec) / G01–G05 (24 Dec)

---

## 1. Verified Dataset Snapshot (`khmer_hw_ocr_v1.0_gold.zip`)

- **Source:** Google Drive shared folder `Gold-Dataset-KHW` (owner: `longhim99`)
- **Columns:** `file_name, text, script, legibility, page_id, writer_id`
- **Normalization:** Unicode NFC + `U+200B` removed + whitespace collapsed
- **Train Charset Size:** `156` unique characters (`data/prepared/charset.txt`)

| Split | Lines | Pages | Writers | Empty Labels | Rule |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`train`** | 1,606 | 363 | 36 | 0 | May add external data here **only** |
| **`val`** | 194 | 53 | 6 | — | Untouched — validation & checkpoint selection only |
| **`test`** | 217 | 51 | 6 | — | Untouched — final scoring **only** (same for all models) |
| **Total** | **2,017** | **467** | **48** | — | |

*(Note: Official `test` set has **215 Khmer lines, 2 mixed lines, and 0 pure-Latin lines**.)*

---

## 2. Experiment Scoreboard (217-Line Test Set, NFC Normalized)

| Model | Training Data | Lines | CER (%) | WER (%) | Exact (%) | Khmer CER (%) | Latin CER (%) | Mixed CER (%) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **TrOCR-Khmer (`gold_plus_ext`, RTX 5070)** | Gold + Thareah + SoyVitou + Khmer-pretrained | 217 | **11.89** | **66.09** | 27.19 | **11.96** | - | **4.29** | Done (39.5 min) |
| **TrOCR-Khmer (`gold_plus_ext`, Colab Pro)** | Gold + Thareah + SoyVitou + Khmer-pretrained | 217 | **12.10** | 67.05 | **27.65** (60/217) | 12.17 | - | **4.29** | Done (ep 4, val 11.70%) |
| **TrOCR E2 (`khmerclipper-trocr-khmer`)** | Gold `train` (1,606) + Khmer-pretrained init | 217 | **12.68** | _Pending `src.evaluate`_ | 26.73 (58/217) | _TBD_ | _TBD_ | _TBD_ | Done (ep 3, val 12.45%) |
| **Netra-OCR Fine-Tuned (`gold_plus_ext`)** | Gold + Thareah + SoyVitou | 217 | **17.07** | 73.22 | 24.42 | 17.13 | - | 11.43 | Done (ep 11 best, ~13 min) |
| **CRNN + BiLSTM + CTC (`gold_plus_ext`, T4)** | Gold + Thareah + SoyVitou | 217 | **17.49** | 84.78 | 9.68 | 17.42 | - | 24.29 | Done (ep 49, val 16.11%) |
| **CRNN + BiLSTM + CTC (`gold_plus_ext`, 5070)** | Gold + Thareah + SoyVitou | 217 | **17.61** | 90.17 | 9.22 | 17.58 | - | 21.43 | Done (81.6 min) |
| **CRNN + BiLSTM + CTC (`gold_only`, T4)** | Gold `train` (1,606) | 217 | **25.57** | 92.49 | 4.15 | 25.57 | - | 25.71 | Done (ep 49, val 22.18%) |
| **PARSeq (`gold_plus_ext`, RTX 5070)** | Gold + Thareah + SoyVitou | 217 | **26.68** | 91.71 | 7.83 | 26.77 | - | 17.14 | Done (94.1 min) |
| **PaddleOCR-rec (`gold_plus_ext`, RTX 5070)** | Gold + Thareah + SoyVitou (no pretrain) | 217 | **42.54** | 94.99 | 1.84 | 42.62 | - | 34.29 | Done (78.7 min) |
| **Netra-OCR (zero-shot baseline)** | Printed Khmer (no fine-tune) | 217 | **50.92** | 155.88 | 1.38 | 50.81 | - | 62.86 | Done |

---

## 3. Notebooks & Code Status

- [x] Shared pipeline (`src/text_utils.py`, `src/metrics.py`, `src/prepare_data.py`, `src/evaluate.py`, `src/compare_models.py`) — **8/8 unit tests passing**
- [x] `demo/app.py` — Gradio UI scaffold (wire best model weights in `load_predictor()`)
- [x] `notebooks/01_data_and_eval_colab.ipynb` — Auto-clones repo, unzips `khmer_hw_ocr_v1.0_gold.zip`, prepares `data/prepared`
- [x] `notebooks/02_baseline_compare_colab.ipynb` — Ran real `netra-ocr` zero-shot baseline (**50.92% CER**)
- [x] `notebooks/03_crnn_bilstm_ctc_colab.ipynb` — Ran `gold_only` (**25.57% CER**) and `gold_plus_ext` (**17.49% CER**, **-65.7% relative vs. baseline!**)
- [x] `notebooks/04_trocr_khmer_colab.ipynb` — Ran `gold_plus_ext` (**12.10% CER / 27.65% exact match**, best epoch 4!) — **NEW TEAM BEST!** (Un Tithnarin E2 `gold_only`: **12.68% CER**)
- [x] `notebooks/05_parseq_khmer_colab.ipynb` (Lim Panha) — Completed on RTX 5070: **26.68% CER** (`7.83%` exact match)
- [x] `notebooks/06_paddleocr_khmer_colab.ipynb` (Leng Sokpunleu) — Completed on RTX 5070: **42.54% CER** (no pretrained weights)
- [x] `notebooks/07_netra_ocr_finetune_colab.ipynb` (Won Sreymey) — Completed on RTX 5070: **17.07% CER / 24.42% exact match**!

---

## 4. Key Findings & Paper Notes

- **Domain gap (baseline):** Zero-shot printed-Khmer `Netra-OCR` scores **50.92% CER** (only **1.38%** exact match, ~3/217 lines), proving fine-tuning on real handwritten Khmer is essential.
- **CRNN+BiLSTM+CTC (`gold_only`):** Training from scratch on only the **1,606 Gold lines** cut CER in **half** (`50.92%` → **`25.57%`**, **-25.35 pts / 49.8% relative**), WER from `155.88%` → `92.49%`, and tripled exact match (`1.38%` → `4.15%`). Best checkpoint at **epoch 49** (`val CER 22.18%`).
- **CRNN+BiLSTM+CTC (`gold_plus_ext`):** Adding `Thareah/khmer-handwriting` (`train`) + `SoyVitou 4.2k` (90% `train`) cut CER a further **-8.08 pts** (`25.57%` → **`17.49%`**, **-31.6% relative**) and more than doubled exact match (`4.15%` → **`9.68%`**). Overall vs. zero-shot `Netra-OCR` baseline (`50.92%`), that is **-33.43 pts (65.7% relative CER reduction)** and **7× exact match** (`1.38%` → `9.68%`). Best checkpoint at **epoch 49** (`val CER 16.11%`).
- **TrOCR E2 (`kcsheang/khmerclipper-trocr-khmer`, Un Tithnarin):** Using only Gold `train` (1,606 lines) with a Khmer-pretrained TrOCR checkpoint (334M params), reached **12.68% code-point CER** (**26.73% exact match**, 58/217 lines) and **17.57% grapheme CER** in just 3 epochs (~33 min on T4). Note: reported `34.14%` WER uses `khmercut`—re-score `final_test_predictions.csv` via `src.evaluate` before putting WER in the main table.
- **TrOCR-Khmer (`gold_plus_ext`, NEW TEAM BEST):** Fine-tuning `kcsheang/khmerclipper-trocr-khmer` on Gold + `Thareah` + `SoyVitou` reached **`12.10%` CER**, **`67.05%` WER**, and **`27.65%` exact match (60/217 lines)** at **epoch 4** (`val CER 11.70%`; early stopped at epoch 6). Mixed lines (2 lines) dropped to **`4.29%` CER**. Overall vs. zero-shot `Netra-OCR` (`50.92%`), that is **-38.82 pts (76.2% relative CER reduction)** and **20× exact match** (`1.38%` → `27.65%`). Beat E2 `gold_only` (`12.68%`) by **-0.58 pts**.
- **Code-switching difficulty:** Mixed Khmer+Latin lines (**2 lines**) score **62.86% CER** (`242.86%` WER, `0.00%` exact) vs. **50.81% CER** (`154.69%` WER, `1.40%` exact) on pure Khmer lines (**215 lines**). Because there are only 2 mixed lines, treat that percentage with caution in the paper.
- **Dataset nuance:** `test/metadata.csv` has **215 Khmer, 2 mixed, and 0 pure-Latin lines** (`Latin CER = -`). Also includes a `legibility` column (e.g., `partly unclear`) useful for error analysis.
- **Evaluation hygiene:** All predictions and labels are NFC-normalized with `U+200B` removed before CER/WER calculation.

---

## 5. Next Actions

1. Run `notebooks/03_crnn_bilstm_ctc_colab.ipynb` on Colab `T4 GPU` with `USE_EXTERNAL_DATA = False` → record `gold_only` CER.
2. Re-run `notebooks/03_crnn_bilstm_ctc_colab.ipynb` with `USE_EXTERNAL_DATA = True` → record `gold_plus_ext` ablation CER.
3. Build and run remaining team notebooks (`TrOCR`, `PARSeq`, `PaddleOCR`, `Netra-OCR` fine-tune).
4. Wire the best checkpoint into `demo/app.py`.
5. Finalize submission deliverables: ACET paper (4–6 pages), PDF slides (15 min + 5 min Q&A), best model weights link, and 217-line predictions CSV.
