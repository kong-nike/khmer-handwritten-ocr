# Computer Vision Final Project: Khmer Handwritten Text Recognition (OCR)

> **Project Topic:** *A Comparative Study of Deep Learning Architectures for Line-Level Bilingual Khmer–Latin Handwritten Text Recognition*  
> **Course:** Computer Vision — School of Digital Engineering, CADT (Institute of Digital Technology)  
> **Instructors:** Dr. Ly Rottana (`rottana.ly@cadt.edu.kh`), Mr. Him Soklong (`soklong.him@cadt.edu.kh`)  
> **Weight:** 40% of final course score  
> **Submission Deadline:** **20 December 2026**

---

## 1. Project Objective

Every group works on the same task: **line-level Khmer handwritten text recognition (OCR)**.

- **Input:** An image of one handwritten text line.
- **Output:** Its transcription.
- **Scope:** Real student notes often mix Khmer and English/Latin words, so models must handle **Khmer**, **Latin**, and **mixed** lines.
- **Fair Comparison:** The whole class builds the dataset together; each group trains and compares its own models, and everyone evaluates on the **exact same 217-line test set**.

---

## 2. Team Members & Assigned Models

*(From the confirmed team registration spreadsheet)*

### Suggested Project Topics
- **Primary (spreadsheet & ACET paper):** *A Comparative Study of Deep Learning Architectures for Line-Level Bilingual Khmer–Latin Handwritten Text Recognition*
- **Shorter (for the spreadsheet):** *Comparative Evaluation of OCR Models for Mixed Khmer–English Handwritten Text Recognition*
- **Specific (naming models):** *Benchmarking CRNN-CTC, TrOCR, PARSeq, PaddleOCR, and Netra-OCR on Line-Level Khmer Handwritten Text Recognition*

| Name | Student ID | Email | Role | Assigned Approach / Model | Fit | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Lim Panha** | `IDTB100344` | `panha.lim@student.cadt.edu.kh` | Team Leader | PARSeq (Permuted Autoregressive Sequence) | Good fit | Confirmed |
| **Lean Sokkong** | `IDTB100317` | `sokkong.lean@student.cadt.edu.kh` | Team Member | Khmer-Handwritten-OCR (CRNN + BiLSTM + CTC) | Very good fit | Confirmed |
| **Un Tithnarin** | `IDTB100270` | `tithnarin.un@student.cadt.edu.kh` | Team Member | Thareah Khmer handwriting (TrOCR / transformer…) | Very good fit | Confirmed |
| **Leng Sokpunleu** | `IDTB100315` | `sokpunleu.leng@student.cadt.edu.kh` | Team Member | PaddleOCR | Good fit | Confirmed |
| **Won Sreymey** | `IDTB100155` | `sreymey.won@student.cadt.edu.kh` | Team Member | Netra-OCR | Very good fit | Confirmed |

> *Note: In the spreadsheet screenshot, the end of Un Tithnarin's approach text is slightly clipped after `TrOCR (transformer`.*

### Model Fit & Implementation Notes
Overall, the 5 assigned approaches form a strong **comparative study** across distinct OCR families (CTC/CNN-RNN, Permutation AR Transformer, Encoder–Decoder Transformer, industrial OCR, and a pretrained Khmer OCR model).

- **Lim Panha — PARSeq:** Strong modern Transformer recognizer for irregular handwriting and mixed scripts. Because 1,606 class training lines is small for a Transformer, pre-train on synthetic Khmer+English data first (or fine-tune from pretrained weights) and ensure the charset covers full NFC Khmer + Latin + digits.
- **Lean Sokkong — CRNN + BiLSTM + CTC:** Explicitly listed as an example in the project brief and proven on Khmer handwriting (`mengheang/khmer-handwritten-ocr`). Fast to train on small data; preserve aspect ratio when resizing so tall Khmer subscripts/diacritics are not squashed.
- **Un Tithnarin — TrOCR (with `Thareah/khmer-handwriting`):** TrOCR is explicitly recommended in the brief. Clarify that `Thareah/khmer-handwriting` is a **dataset** (2,891 lines, MIT), not a model—frame this as **TrOCR fine-tuned on class train + `Thareah/khmer-handwriting`**, and verify the tokenizer supports Khmer Unicode properly.
- **Leng Sokpunleu — PaddleOCR:** Fast, practical, and well-suited for the demo app. Fine-tune the recognition (`rec`) model with a **custom Khmer + Latin dictionary** rather than using default weights alone, and disable text detection (`det=False`) when evaluating on the 217 pre-cropped test lines.
- **Won Sreymey — Netra-OCR:** Explicitly named in the brief as the **zero-shot baseline** (trained on printed Khmer). Report **both** zero-shot Netra-OCR (team baseline) and a **fine-tuned Netra-OCR** variant on the handwritten train set so every member contributes a trained model.

---

## 3. Project Phases & Key Dates

| Phase / Milestone | Details | Date / Status |
| :--- | :--- | :--- |
| **Phase 1 – Data Collection** | Each student photographed 15 pages of their own handwriting and uploaded to Google Drive | Completed |
| **Phase 2 – Data Annotation** | Dual independent annotation in [Label Studio](https://label-cv.anarn.dev); instructors resolve disagreements | Deadline: 5 December 2026 |
| **Dataset Release** | Fixed `train` / `val` / `test` split released | 7 December 2026 |
| **Phase 3 – Modelling** | Train, evaluate, and compare member models against a zero-shot baseline | Ongoing |
| **Project Submission** | Code, weights, predictions CSV, paper, slides, and demo | **20 December 2026** |
| **Presentation (Group 2: G06–G10)** | 15 min presentation + 5 min Q&A | 21 December 2026 |
| **Presentation (Group 1: G01–G05)** | 15 min presentation + 5 min Q&A | 24 December 2026 |

---

## 4. Class Dataset Split & Instructor Rules

*(From the project description PDF and Telegram announcement from Kimleangchhay SONG)*

| Split | Lines | Pages | Writers |
| :--- | ---: | ---: | ---: |
| **train** | 1,606 | 363 | 36 |
| **val** | 194 | 53 | 6 |
| **test** | 217 | 51 | 6 |
| **Total** | **2,017** | **467** | **48** |

### Important Instructor Note (Telegram)
> If you add any external dataset, you may **add it to the `train` set only**. Keep the **`test` set (217 lines)** completely untouched and identical across all groups so reported evaluation metrics are directly comparable.

### Data Rules
1. **Never train or tune on the class test set** (217 lines). Report your class test score separately from any public dataset test split.
2. **Unicode normalization:** Normalize every label to **Unicode NFC** and remove zero-width spaces (`U+200B`) before training and scoring.
3. **Cleaning allowed:** The class labels contain some errors. Cleaning or filtering the **training** data is allowed and counts as a contribution if clearly documented in the paper.
4. **Deduplication:** Check for duplicates and near-duplicates (e.g., perceptual hashing) before merging external datasets. Do **not** count both `SoyVitou/khmer-handwritten-dataset-4.2k` and `tozenz/khmer-handwriting-data` (they share the same source images).
5. **Split discipline:** When splitting external datasets, split by **page or writer** (not by line) to avoid optimistic leakage.
6. **Attribution & licenses:** State exactly which datasets you trained on and how many lines came from each. Respect licenses and note datasets without a stated license or non-commercial models.

---

## 5. External Dataset Resources

*(Summarized from `Khmer Handwriting Datasets.pdf`)*

### 5.1 Modern Handwritten Khmer (~11k raw / ~10k cleaned)

| # | Dataset | Source | Sample Type | Size | License | Notes |
| :- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `Thareah/khmer-handwriting` | Hugging Face | Handwritten line (grayscale, ~111 px high) + transcription | 2,891 lines / 147 pages (`2,311 / 291 / 289`) | MIT | Closest match to our task; split by page; NFC-normalized (117 chars). README load name is wrong—use `load_dataset("Thareah/khmer-handwriting")`. |
| 2 | `SoyVitou/khmer-handwritten-dataset-4.2k` | Hugging Face / GitHub | Single characters, words, short lines | 4,202 images (single `train` split) | MIT | Most-used Khmer handwriting set; ~685 English-only & ~139 digit-only rows. Create your own split with a fixed seed. |
| 3 | `tozenz/khmer-handwriting-data` | Hugging Face | Cleaned copy of #2 | 3,378 kept (`2,905 / 255 / 218`) | Not stated | **Same source as #2 — do not count both.** English-only and digit-only rows removed (`cleaned/report.txt`). |
| 4 | `LaySopanha/Khmer-Handwritten-Dataset` | GitHub | Word/line snippets (background masked white) | 154 pages, ~3.9k snippets (4,189 files) | CC BY 4.0 | CADT capstone project. `crops/` + `labels.csv` (`file_name,text`). Uses Git LFS (`git lfs install && git lfs pull`). No split provided. |

### 5.2 Clarifications on Previously Listed Items
- `mengheang/khmer-handwritten-ocr` — This is a **model**, not a dataset (CRNN+CTC + line detector, CC BY-NC 4.0). Reports **11.6% CER** on dataset #2. Good baseline to beat.
- `Thareah/khmer-handwriting` — Appeared twice in the original list (it is #1 above).
- `keatchakravuth/khmer-annotation` (Kaggle) — Described as **printed** documents with word-level labels (~284k word images) for word spotting; treat as printed pre-training data, not handwriting.

### 5.3 Optional Historical & Restricted Sets
- **SleukRith Set** (`donavaly/SleukRith-Set` / `SEACrowd/sleukrith_ocr`) — 657 palm-leaf manuscript pages (~204k isolated char patches, 111 classes, license not stated). Different style from notebook handwriting.
- **UKTR benchmark** (arXiv `2603.00702`, Feb 2026) — Real handwritten & scene-text sets (gated, in review).
- **Khmer online handwriting (ITC)** — Pen-trajectory data (298 writers, 4,878 words); no public download found.
- **Gated Hugging Face sets** (request access): `CADT-IDRI/khmer-sala-ocr-16k`, `muyleanging/Chakkhu-OCR-Khmer-Data`.

### 5.4 Printed / Synthetic Khmer (For Pre-Training)
> **Tip:** Pre-train on printed/synthetic data first, then fine-tune on real handwriting (the `mengheang` model found sequential pre-training + fine-tuning helped, while mixing them did not).

| Dataset | Size | License | Notes |
| :--- | :--- | :--- | :--- |
| `emhengly/khmer-text-recognition-dataset` (Kaggle) | 136,117 word images, 10 fonts | Apache 2.0 | Printed word recognition (`labels.txt`). Used to pre-train `mengheang`. |
| `emhengly/khmer-text-detection-dataset` (Kaggle) | 10,050 synthetic pages | Apache 2.0 | Word/line/paragraph boxes (XML + YOLOv8 format). |
| `Chanrith123333/khmer_english_ocr_image_line` | ~12.1M lines | CC BY 4.0 | Khmer + English code-mixed lines (ungated mirror of `mrrtmob/khmer_english_ocr_image_line`). |
| `SoyVitou/KhmerSynthetic1M` | ~1M | Apache-2.0 | More font variety. |
| `KimkosalYon/khmer-ocr-200k-siemreap-arial` | 200k | MIT | Single font, natural sentences. |
| `Sokheng/khmer-synthetic-ocr-v1-100k` | 100k | CC BY 4.0 | Receipts, menus, price tags. |
| `SoyVitou/62k-images-khmer-printed-dataset` | 62k | MIT | Book-style printed text with punctuation. |
| **KHOB benchmark** (EKYC Solutions, GitHub) | Small | See repo | Real printed/photographed Khmer documents — **test set only**, do not train. |

*Example pre-training mix used by `mengheang`: 386k images = KimkosalYon 200k + Em Hengly 136k + SoyVitou 62k.*

### 5.5 Existing Models to Compare Against
- `mengheang/khmer-handwritten-ocr` — Handwriting-focused CRNN (CC BY-NC 4.0).
- `INGMUYLEANG/chakkhu-ocr` — Khmer + English OCR (includes the 2,311 Thareah training lines).
- `Thareah/ThaOCR-models` — Small ONNX document OCR with a handwriting variant.
- `Sokheng/anaksor-ocr` — Mainly printed; useful as a "printed-only" reference.

### 5.6 Quick-Start Data Loading Snippet

```python
import unicodedata
from datasets import load_dataset, concatenate_datasets

def clean(ex):
    t = unicodedata.normalize("NFC", ex["text"]).replace("\u200b", "")
    return {"text": " ".join(t.split())}

thareah = load_dataset("Thareah/khmer-handwriting")  # train / validation / test
soy = load_dataset("SoyVitou/khmer-handwritten-dataset-4.2k")["train"]
soy = soy.train_test_split(test_size=0.1, seed=42)   # create your own split

train = concatenate_datasets([
    thareah["train"].map(clean).select_columns(["image", "text"]),
    soy["train"].map(clean).select_columns(["image", "text"]),
])
print(len(train), train[0]["text"])
```

---

## 6. Modelling & Evaluation Requirements

### Experiment Results Tracker (217-Line Class Test Set, NFC Normalized)

| Model | Lines | CER (%) | WER (%) | Exact (%) | Khmer CER (%) | Latin CER (%) | Mixed CER (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TrOCR-Khmer (`gold_plus_ext`)** | 217 | **12.10** | **67.05** | **27.65** | **12.17** | - | **4.29** |
| **CRNN+BiLSTM+CTC (`gold_plus_ext`)** | 217 | **17.49** | 84.78 | 9.68 | 17.42 | - | 24.29 |
| **CRNN+BiLSTM+CTC (`gold_only`)** | 217 | **25.57** | 92.49 | 4.15 | 25.57 | - | 25.71 |
| **Netra-OCR (zero-shot baseline)** | 217 | **50.92** | 155.88 | 1.38 | 50.81 | - | 62.86 |

- **Baseline (Zero-shot):** Run an existing Khmer OCR model without fine-tuning (e.g., **Netra-OCR**, trained on printed Khmer) on the 217-line test set and report its score.
- **Member Models:** Each team member fine-tunes or trains their assigned model/approach on the training data.
- **Comparative Study:** Compare all member models against the zero-shot baseline.
- **Metrics:**
  - **Character Error Rate (CER)** — main metric.
  - **Word Error Rate (WER)**.
  - Apply **Unicode NFC normalization** to both predictions and ground-truth labels before computing scores.
  - Report **CER separately** for **Khmer**, **Latin**, and **mixed** lines.
- **Analysis:** Show examples of typical errors, and explain what helped, what did not, and why.

---

## 7. Submission Deliverables

- [ ] **GitHub repository** with well-commented source code and a `README` explaining how to train and evaluate each model.
- [ ] **Trained model weights** (e.g., Hugging Face model link) + best model's predictions on the 217-line test set as a **CSV file** (`line ID, predicted text`).
- [ ] **Research Paper** (ACET template, **4–6 pages** excluding references).
- [ ] **Presentation Slides (PDF)** — 15 minutes presentation + 5 minutes Q&A; **every member presents a part**.
- [ ] **Demo** — a simple app or notebook where a user uploads a handwritten line image and sees the recognized text.

---

## 8. Grading Rubric (40% of Course Final Score)

### Presentation (100%)

| Component | Weight |
| :--- | ---: |
| Introduction | 10% |
| Literature Review | 10% |
| Dataset | 15% |
| Methodology | 15% |
| Experiments and Results | 15% |
| Demo | 15% |
| Individual Performance | 10% |
| Individual Q&A | 10% |
| **Total** | **100%** |

### Paper (100%)

| Component | Weight |
| :--- | ---: |
| Abstract | 10% |
| Introduction | 10% |
| Literature Review | 10% |
| Dataset | 10% |
| Methodology | 15% |
| Experiments and Results | 15% |
| Discussion and Conclusion | 10% |
| Bibliography | 5% |
| Code Preparation | 15% |
| **Total** | **100%** |

---

## 9. Files in This Folder

- [`2026_CV_Project_Description.pdf`](file:///c:/Users/User/OneDrive/Desktop/Y4-T1/CV/CV_PROJECT/2026_CV_Project_Description.pdf) — Official assignment brief, deliverables, dates, and grading rubric.
- [`Khmer Handwriting Datasets.pdf`](file:///c:/Users/User/OneDrive/Desktop/Y4-T1/CV/CV_PROJECT/Khmer%20Handwriting%20Datasets.pdf) — Student resource list of public Khmer handwriting & synthetic datasets, baselines, rules, and quick-start snippet.
