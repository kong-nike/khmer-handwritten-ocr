"""Gradio Demo App — Line-Level Khmer Handwritten Text Recognition (OCR).

Supports live inference comparing our best fine-tuned model against CRNN and
the zero-shot Netra-OCR baseline:
  - TrOCR-Khmer (gold_plus_ext)        [11.89% / 12.10% CER — Best]
  - CRNN + BiLSTM + CTC (gold_plus_ext)[17.49% / 17.61% CER]
  - Netra-OCR (zero-shot baseline)     [50.92% CER]

Set environment variable `CV_MODELS_DIR` if your weights are stored somewhere
other than `/content/drive/MyDrive/CV_PROJECT_STORAGE/models`.

Run on Colab (public link with --share) or locally:
    python demo/app.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

# Ensure repo root is importable when running `python demo/app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.text_utils import detect_script, normalize_text  # noqa: E402

HF_REPO_ID = os.environ.get("CV_HF_REPO_ID", "kong-nike/khmer-handwritten-ocr-models")
DEFAULT_MODELS_DIR = Path(
    os.environ.get("CV_MODELS_DIR", "/content/drive/MyDrive/CV_PROJECT_STORAGE/models")
)

MODEL_CHOICES = [
    "TrOCR-Khmer (gold_plus_ext — Best)",
    "CRNN + BiLSTM + CTC (gold_plus_ext)",
    "Netra-OCR (zero-shot baseline)",
]

_PREDICTOR_CACHE: dict[str, Callable[[Image.Image], str]] = {}


def _resolve_trocr_dirs(models_dir: Path) -> tuple[Path, Path]:
    ckpt_dir = models_dir / "trocr" / "gold_plus_ext" / "best_model"
    proc_dir = models_dir / "trocr" / "gold_plus_ext" / "best_processor"
    if ckpt_dir.exists():
        return ckpt_dir, (proc_dir if proc_dir.exists() else ckpt_dir)
    # Fallback: download straight from Hugging Face Hub
    from huggingface_hub import snapshot_download
    local_root = Path(
        snapshot_download(
            repo_id=HF_REPO_ID,
            allow_patterns=["trocr/gold_plus_ext/best_model/*", "trocr/gold_plus_ext/best_processor/*"],
        )
    )
    hf_ckpt = local_root / "trocr" / "gold_plus_ext" / "best_model"
    hf_proc = local_root / "trocr" / "gold_plus_ext" / "best_processor"
    return hf_ckpt, (hf_proc if hf_proc.exists() else hf_ckpt)


def _build_trocr_predictor(models_dir: Path) -> Callable[[Image.Image], str]:
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    ckpt_dir, proc_dir = _resolve_trocr_dirs(models_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = TrOCRProcessor.from_pretrained(proc_dir if proc_dir.exists() else ckpt_dir)
    model = VisionEncoderDecoderModel.from_pretrained(ckpt_dir).to(device).eval()

    def _infer(img: Image.Image) -> str:
        # IMPORTANT: Do NOT pad_to_square — khmerclipper-trocr-khmer expects direct resize
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        pixel_values = processor(images=rgb, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            gen_ids = model.generate(pixel_values, max_new_tokens=128, num_beams=4)
        return processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]

    return _infer


def _build_crnn_predictor(models_dir: Path) -> Callable[[Image.Image], str]:
    import numpy as np
    import torch
    import torch.nn as nn

    ckpt_path = models_dir / "crnn_bilstm_ctc" / "gold_plus_ext" / "best_model.pt"
    if not ckpt_path.exists():
        # Fallback: download straight from Hugging Face Hub
        from huggingface_hub import hf_hub_download
        ckpt_path = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename="crnn_bilstm_ctc/gold_plus_ext/best_model.pt",
            )
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    charset = state["charset"]
    idx_to_char = {i + 1: ch for i, ch in enumerate(charset)}

    class CRNN(nn.Module):
        def __init__(self, num_classes: int, hidden_size: int = 256):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
                nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
                nn.MaxPool2d((2, 1), (2, 1)),
                nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
                nn.MaxPool2d((2, 1), (2, 1)),
                nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
                nn.MaxPool2d((4, 1), (4, 1)),
            )
            self.rnn = nn.LSTM(512, hidden_size, num_layers=2, bidirectional=True, dropout=0.2)
            self.classifier = nn.Linear(hidden_size * 2, num_classes)

        def forward(self, x):
            feat = self.cnn(x).squeeze(2).permute(2, 0, 1)
            seq, _ = self.rnn(feat)
            return self.classifier(seq)

    model = CRNN(num_classes=len(charset) + 1).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    def _infer(img: Image.Image) -> str:
        gray = ImageOps.exif_transpose(img).convert("L")
        w, h = gray.size
        target_h = 64
        new_w = max(8, min(1024, int(round(w * (target_h / max(h, 1))))))
        gray = gray.resize((new_w, target_h), Image.BILINEAR)
        arr = (1.0 - np.array(gray, dtype=np.float32) / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            seq = model(tensor).argmax(dim=2).squeeze(1).cpu().tolist()
        chars, prev = [], 0
        for idx in seq:
            if idx != 0 and idx != prev:
                chars.append(idx_to_char[idx])
            prev = idx
        return "".join(chars)

    return _infer


def _build_netra_zeroshot_predictor() -> Callable[[Image.Image], str]:
    from netra_ocr.recognition import recognize

    def _infer(img: Image.Image) -> str:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            rgb.save(tmp.name)
            tmp_path = tmp.name
        try:
            return recognize(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return _infer


def load_predictor(model_name: str, models_dir: Path = DEFAULT_MODELS_DIR) -> Callable[[Image.Image], str]:
    """Load and cache the requested OCR model predictor."""
    if model_name in _PREDICTOR_CACHE:
        return _PREDICTOR_CACHE[model_name]

    if model_name.startswith("TrOCR-Khmer"):
        pred = _build_trocr_predictor(models_dir)
    elif model_name.startswith("CRNN"):
        pred = _build_crnn_predictor(models_dir)
    elif model_name.startswith("Netra-OCR"):
        pred = _build_netra_zeroshot_predictor()
    else:
        raise ValueError(f"Unknown model choice: {model_name}")

    _PREDICTOR_CACHE[model_name] = pred
    return pred


def predict_line(image: Image.Image | None, model_name: str) -> tuple[str, str]:
    """Run OCR inference on a single uploaded handwritten text line."""
    if image is None:
        return "", "Please upload a handwritten line image first."

    try:
        predictor = load_predictor(model_name)
    except Exception as exc:
        return "", f"Could not load **{model_name}**: `{exc}`"

    raw_text = predictor(image)
    clean_text = normalize_text(raw_text)
    script = detect_script(clean_text)
    return clean_text, f"Model: **{model_name}** | Detected script: `{script}` | Length: `{len(clean_text)}` chars"


def build_app():
    import gradio as gr

    with gr.Blocks(title="Khmer Handwritten OCR Demo") as demo:
        gr.Markdown(
            "# Khmer Handwritten Text Recognition (Line-Level OCR)\n"
            "Upload an image of a single handwritten line (Khmer, Latin, or mixed) "
            "and compare our best fine-tuned **TrOCR-Khmer (11.89% / 12.10% CER)** against "
            "**CRNN+BiLSTM+CTC (17.49% CER)** and the **Netra-OCR zero-shot baseline (50.92% CER)**."
        )
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="pil", label="Handwritten Line Image")
                model_dd = gr.Dropdown(
                    choices=MODEL_CHOICES,
                    value=MODEL_CHOICES[0],
                    label="Model",
                )
                run_btn = gr.Button("Recognize Text", variant="primary")
            with gr.Column():
                text_out = gr.Textbox(label="Recognized Text (NFC Normalized)", lines=3)
                info_out = gr.Markdown(label="Info")

        run_btn.click(
            fn=predict_line,
            inputs=[img_in, model_dd],
            outputs=[text_out, info_out],
        )
    return demo


if __name__ == "__main__":
    share = "--share" in sys.argv or os.environ.get("GRADIO_SHARE", "").lower() == "true"
    app = build_app()
    app.launch(share=share)
