"""Shared Tesseract OCR helpers returning tokens with bounding boxes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytesseract
from PIL import Image


@dataclass
class OCRToken:
    text: str
    left: int
    top: int
    width: int
    height: int
    conf: float
    line_num: int
    block_num: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def cx(self) -> float:
        return self.left + self.width / 2.0

    @property
    def cy(self) -> float:
        return self.top + self.height / 2.0


def run_ocr(image: Image.Image | np.ndarray, lang: str = "eng") -> list[OCRToken]:
    """Run Tesseract and return word-level tokens with layout metadata."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    # Upscale small receipt scans for Tesseract
    w, h = image.size
    scale = 1.0
    if max(w, h) < 1200:
        scale = 1200 / max(w, h)
        image = image.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    data = pytesseract.image_to_data(
        image, lang=lang, config="--psm 6", output_type=pytesseract.Output.DICT
    )
    tokens: list[OCRToken] = []
    n = len(data["text"])
    for i in range(n):
        text = (data["text"][i] or "").strip()
        if not text:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if conf < 0:
            continue
        tokens.append(
            OCRToken(
                text=text,
                left=round(int(data["left"][i]) / scale),
                top=round(int(data["top"][i]) / scale),
                width=round(int(data["width"][i]) / scale),
                height=round(int(data["height"][i]) / scale),
                conf=conf,
                line_num=int(data["line_num"][i]),
                block_num=int(data["block_num"][i]),
            )
        )
    return tokens


def tokens_to_text(tokens: list[OCRToken]) -> str:
    """Join tokens into a rough reading-order string."""
    return " ".join(t.text for t in tokens)


def image_size(image: Image.Image | np.ndarray) -> tuple[int, int]:
    if isinstance(image, np.ndarray):
        h, w = image.shape[:2]
        return w, h
    return image.size
