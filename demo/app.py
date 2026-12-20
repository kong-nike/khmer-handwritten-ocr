"""Gradio Demo App — Line-Level Khmer Handwritten Text Recognition (OCR).

Allows a user to upload a handwritten line image, select a model, and view
the Unicode NFC-normalized transcription.

Plug in your trained model weights inside `load_predictor(model_name)`.

Run locally or on Colab:
    python demo/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

from PIL import Image

# Ensure repo root is importable when running `python demo/app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.text_utils import detect_script, normalize_text  # noqa: E402

MODEL_CHOICES = [
    "Netra-OCR (Zero-shot Baseline)",
    "PARSeq (Lim Panha)",
    "CRNN + BiLSTM + CTC (Lean Sokkong)",
    "TrOCR (Un Tithnarin)",
    "PaddleOCR (Leng Sokpunleu)",
    "Netra-OCR Fine-tuned (Won Sreymey)",
]

# Optional cache for loaded model inference callables
_PREDICTOR_CACHE: dict[str, Callable[[Image.Image], str]] = {}


def load_predictor(model_name: str) -> Callable[[Image.Image], str] | None:
    """Return a callable `image -> raw_text` for the selected model.

    Replace the stub below with your real model loader once weights are saved
    (e.g., from Hugging Face Hub or `checkpoints/`).
    """
    if model_name in _PREDICTOR_CACHE:
        return _PREDICTOR_CACHE[model_name]

    # Example hook for a Hugging Face TrOCR model:
    # if model_name == "TrOCR (Un Tithnarin)":
    #     import torch
    #     from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    #     ckpt = "checkpoints/trocr_khmer"
    #     processor = TrOCRProcessor.from_pretrained(ckpt)
    #     model = VisionEncoderDecoderModel.from_pretrained(ckpt).eval()
    #     def _infer(img: Image.Image) -> str:
    #         inputs = processor(images=img.convert("RGB"), return_tensors="pt")
    #         with torch.no_grad():
    #             ids = model.generate(**inputs)
    #         return processor.batch_decode(ids, skip_special_tokens=True)[0]
    #     _PREDICTOR_CACHE[model_name] = _infer
    #     return _infer

    return None


def predict_line(image: Image.Image | None, model_name: str) -> tuple[str, str]:
    """Run OCR inference on a single uploaded handwritten text line."""
    if image is None:
        return "", "Please upload a handwritten line image first."

    predictor = load_predictor(model_name)
    if predictor is None:
        return (
            "",
            (
                f"No trained weights wired up yet for **{model_name}**.\n"
                "Open `demo/app.py` and implement `load_predictor()` with your "
                "checkpoint path or Hugging Face model ID."
            ),
        )

    raw_text = predictor(image.convert("RGB"))
    clean_text = normalize_text(raw_text)
    script = detect_script(clean_text)
    return clean_text, f"Model: {model_name} | Detected script: {script}"


def build_app():
    import gradio as gr

    with gr.Blocks(title="Khmer Handwritten OCR Demo") as demo:
        gr.Markdown(
            "# Khmer Handwritten Text Recognition (Line-Level OCR)\n"
            "Upload an image of a single handwritten line (Khmer, Latin, or mixed) "
            "and choose a model to view its Unicode NFC-normalized transcription."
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
    app = build_app()
    app.launch(share=False)
