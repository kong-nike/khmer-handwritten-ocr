"""Unicode normalization and script detection utilities for Khmer/Latin OCR.

Rules from project specification:
- Apply Unicode NFC normalization before training and before scoring.
- Remove zero-width spaces (U+200B).
- Collapse repeated whitespace and strip leading/trailing spaces.
"""

from __future__ import annotations

import re
import unicodedata

# Zero-width characters commonly appearing in Khmer text annotations
ZERO_WIDTH_SPACE = "\u200b"
ZERO_WIDTH_NON_JOINER = "\u200c"
ZERO_WIDTH_JOINER = "\u200d"
BOM = "\ufeff"

# Unicode ranges for script tagging
# Khmer block: U+1780..U+17FF, Khmer Symbols: U+19E0..U+19FF
_KHMER_RE = re.compile(r"[\u1780-\u17FF\u19E0-\u19FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def normalize_text(
    text: str | None,
    unicode_form: str = "NFC",
    remove_zwsp: bool = True,
    collapse_whitespace: bool = True,
    strip: bool = True,
) -> str:
    """Normalize a Khmer / Latin / mixed transcription string."""
    if text is None:
        return ""
    out = str(text)
    if remove_zwsp:
        out = out.replace(ZERO_WIDTH_SPACE, "").replace(BOM, "")
    out = unicodedata.normalize(unicode_form, out)
    if collapse_whitespace:
        out = " ".join(out.split())
    elif strip:
        out = out.strip()
    return out


def detect_script(text: str) -> str:
    """Classify a text line into 'khmer', 'latin', 'mixed', or 'other'.

    Uses the normalized text so combining marks are consistent.
    """
    t = normalize_text(text)
    has_khmer = bool(_KHMER_RE.search(t))
    has_latin = bool(_LATIN_RE.search(t))
    if has_khmer and has_latin:
        return "mixed"
    if has_khmer:
        return "khmer"
    if has_latin:
        return "latin"
    return "other"


def canonical_script_tag(raw_tag: str | None, text: str) -> str:
    """Normalize a dataset script tag, falling back to automatic detection."""
    if raw_tag is not None:
        tag = str(raw_tag).strip().lower()
        if tag in {"khmer", "km", "kh"}:
            return "khmer"
        if tag in {"latin", "english", "en", "latn"}:
            return "latin"
        if tag in {"mixed", "mix", "khmer+latin", "bilingual"}:
            return "mixed"
    return detect_script(text)


def build_charset(texts: list[str], normalize: bool = True) -> list[str]:
    """Return a sorted list of unique Unicode characters appearing in texts."""
    chars: set[str] = set()
    for t in texts:
        cleaned = normalize_text(t) if normalize else str(t)
        chars.update(cleaned)
    return sorted(chars)
