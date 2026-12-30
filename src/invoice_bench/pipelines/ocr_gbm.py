"""Pipeline B: OCR tokens + GradientBoosting token classifier with layout features."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from PIL import Image
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder

from invoice_bench.ocr import OCRToken, image_size, run_ocr
from invoice_bench.metrics.field_f1 import normalize_value
from invoice_bench.pipelines.base import BasePipeline

LABELS = [
    "O",
    "total",
    "subtotal",
    "tax",
    "date",
    "vendor",
    "invoice_number",
    "buyer",
    "menu",
]

NUM_RE = re.compile(r"^[0-9]+(?:[.,][0-9]+)?$")
DATE_HINT = re.compile(r"\d{1,4}[-/\.]\d{1,2}[-/\.]\d{1,4}")


def token_features(token: OCRToken, idx: int, tokens: list[OCRToken], w: int, h: int) -> np.ndarray:
    """Hand-crafted layout + lexical features for one OCR token."""
    text = token.text
    low = text.lower()
    prev_t = tokens[idx - 1].text.lower() if idx > 0 else ""
    next_t = tokens[idx + 1].text.lower() if idx + 1 < len(tokens) else ""
    feats = [
        token.left / max(w, 1),
        token.top / max(h, 1),
        token.width / max(w, 1),
        token.height / max(h, 1),
        token.cx / max(w, 1),
        token.cy / max(h, 1),
        token.conf / 100.0,
        len(text),
        float(text.isupper()),
        float(text.istitle()),
        float(bool(NUM_RE.match(text.replace(",", "")))),
        float(bool(DATE_HINT.search(text))),
        float("%" in text),
        float(any(c.isdigit() for c in text)),
        float(any(c.isalpha() for c in text)),
        float(low in {"total", "subtotal", "tax", "vat", "gst", "date", "invoice"}),
        float(prev_t in {"total", "subtotal", "tax", "vat", "gst", "date", "invoice", "no", "number"}),
        float(next_t in {"total", "subtotal", "tax", "vat", "gst"}),
        float("total" in prev_t or "total" in low),
        float("tax" in prev_t or "tax" in low or "vat" in prev_t),
        float("date" in prev_t or "tanggal" in prev_t),
        float(token.top < h * 0.2),
        float(token.top > h * 0.7),
        float(token.left > w * 0.6),
        idx / max(len(tokens), 1),
    ]
    return np.asarray(feats, dtype=np.float32)


def weak_label_token(token: OCRToken, idx: int, tokens: list[OCRToken], gold: dict[str, Any]) -> str:
    """Distant-supervision label: match token text against gold field values."""
    tnorm = normalize_value(token.text)
    prev = tokens[idx - 1].text.lower() if idx > 0 else ""
    for field in ("total", "subtotal", "tax", "date", "vendor", "invoice_number", "buyer", "menu"):
        g = gold.get(field)
        if g is None:
            continue
        gnorm = normalize_value(g)
        if not gnorm:
            continue
        if tnorm and (tnorm == gnorm or (len(tnorm) >= 3 and (tnorm in gnorm or gnorm in tnorm))):
            return field
        raw = token.text.lower().replace(",", "")
        graw = str(g).lower().replace(",", "")
        if raw and (raw == graw or raw in graw.split() or graw in raw):
            return field
        if field == "total" and prev in {"total", "amount", "due"} and NUM_RE.match(token.text.replace(",", "")):
            return "total"
        if field == "tax" and prev in {"tax", "vat", "gst", "ppn"} and NUM_RE.match(token.text.replace(",", "")):
            return "tax"
        if field == "date" and (prev in {"date", "tanggal"} or DATE_HINT.search(token.text)):
            if DATE_HINT.search(token.text):
                return "date"
    return "O"


class OCRGBMPipeline(BasePipeline):
    name = "ocr_gbm"

    def __init__(self):
        self.model: GradientBoostingClassifier | None = None
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(LABELS)

    def fit(
        self,
        images: list[Image.Image],
        golds: list[dict[str, Any]],
        n_estimators: int = 80,
        max_depth: int = 3,
    ) -> "OCRGBMPipeline":
        X_list: list[np.ndarray] = []
        y_list: list[str] = []
        for image, gold in zip(images, golds):
            tokens = run_ocr(image)
            w, h = image_size(image)
            for i, tok in enumerate(tokens):
                X_list.append(token_features(tok, i, tokens, w, h))
                y_list.append(weak_label_token(tok, i, tokens, gold))
        if not X_list:
            raise ValueError("No OCR tokens found for training")
        X = np.stack(X_list)
        y = self.label_encoder.transform(y_list)
        self.model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.1,
            random_state=42,
        )
        self.model.fit(X, y)
        return self

    def extract(self, image: Image.Image) -> dict[str, Any]:
        tokens = run_ocr(image)
        w, h = image_size(image)
        if not tokens:
            return {"parse": {}}
        if self.model is None:
            raise RuntimeError("Fit the GBM on synthetic labeled examples before extracting.")

        X = np.stack([token_features(t, i, tokens, w, h) for i, t in enumerate(tokens)])
        pred_ids = self.model.predict(X)
        pred_labels = self.label_encoder.inverse_transform(pred_ids)

        fields: dict[str, list[str]] = {}
        for tok, lab in zip(tokens, pred_labels):
            if lab == "O":
                continue
            fields.setdefault(lab, []).append(tok.text)

        flat: dict[str, Any] = {}
        for k, vals in fields.items():
            # Prefer the last numeric-looking token for money fields
            if k in {"total", "subtotal", "tax"}:
                cleaned = []
                for v in vals:
                    m = re.search(r"[0-9]+(?:[.,][0-9]+)?", v.replace(" ", ""))
                    if m:
                        cleaned.append(m.group(0))
                nums = [v for v in cleaned if NUM_RE.match(v.replace(",", ""))]
                flat[k] = nums[-1].replace(",", "") if nums else (cleaned[-1] if cleaned else vals[-1])
            elif k == "menu":
                flat[k] = " | ".join(vals)
            else:
                flat[k] = " ".join(vals)
        flat["parse"] = {k: v for k, v in flat.items()}
        flat["n_tokens"] = len(tokens)
        return flat
