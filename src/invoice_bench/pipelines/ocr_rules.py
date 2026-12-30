"""Pipeline A: Tesseract OCR + regex / layout heuristics."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from PIL import Image

from invoice_bench.ocr import OCRToken, image_size, run_ocr, tokens_to_text
from invoice_bench.pipelines.base import BasePipeline

CURRENCY = r"(?:[$€£]|Rp\.?|USD|EUR|IDR)?"
NUM = r"[0-9]+(?:[.,][0-9]+)?"

TOTAL_PATTERNS = [
    re.compile(rf"(?:grand\s*)?total\s*[:\-]?\s*{CURRENCY}\s*({NUM})", re.I),
    re.compile(rf"(?:amount\s*due|balance\s*due)\s*[:\-]?\s*{CURRENCY}\s*({NUM})", re.I),
    re.compile(rf"total\s+amount\s*[:\-]?\s*{CURRENCY}\s*({NUM})", re.I),
    re.compile(rf"total\s+{CURRENCY}\s*({NUM})", re.I),
    re.compile(rf"tot(?:al)?\s*[:\-]?\s*{CURRENCY}\s*({NUM})", re.I),
    # CORD-style: TOTAL on its own line then a number nearby in the joined text
    re.compile(rf"total(?:\s+disc)?(?:\s+\$)?(?:\s+tax)?(?:\s+subtotal)?\s+total\s+{CURRENCY}?\s*({NUM})", re.I),
]
SUBTOTAL_PATTERNS = [
    re.compile(rf"sub[\s\-]?total\s*[:\-]?\s*{CURRENCY}\s*({NUM})", re.I),
]
TAX_PATTERNS = [
    re.compile(rf"(?:tax|vat|gst|ppn)\s*[:\-]?\s*{CURRENCY}\s*({NUM})", re.I),
    re.compile(rf"(?:tax|vat|gst)\s*\(?\d+(?:\.\d+)?%\)?\s*[:\-]?\s*{CURRENCY}\s*({NUM})", re.I),
    re.compile(rf"(?:tax\s*:\s*vat|vat)\s*\([^)]*\)\s*:\s*{CURRENCY}\s*({NUM})", re.I),
    re.compile(rf"(?:tax|vat|gst)[^0-9]{{0,40}}{CURRENCY}\s*({NUM})", re.I),
]
DATE_PATTERNS = [
    re.compile(
        r"(?:date|tanggal|dated)\s*[:\-]?\s*"
        r"(\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}|\d{1,2}-[A-Za-z]{3,9}-\d{2,4})",
        re.I,
    ),
    re.compile(r"\b(\d{1,2}-[A-Za-z]{3}-\d{2,4})\b"),
    re.compile(r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"),
    re.compile(r"\b(\d{4}[-/]\d{1,2}[-/]\d{1,2})\b"),
]
INVOICE_PATTERNS = [
    re.compile(
        r"(?:invoice\s*(?:id|no|num|number|#)?)\s*[:\-]?\s*(INV[A-Za-z0-9\-/]+|[0-9][A-Za-z0-9\-/]{3,})",
        re.I,
    ),
    re.compile(r"\b(INV[\-]?[A-Za-z0-9\-/]+)", re.I),
]
BUYER_PATTERNS = [
    re.compile(r"(?:buyer|bill\s*to|customer|sold\s*to)\s*[:\-]?\s*([A-Z][A-Za-z .'-]{2,40}?)(?=\s{2,}|\n|$|[0-9])", re.I),
]
VENDOR_STOP = {"total", "subtotal", "tax", "date", "invoice", "receipt", "thank", "you"}


def _first_match(patterns: list[re.Pattern], text: str) -> str | None:
    for pat in patterns:
        m = pat.search(text)
        if m:
            return m.group(1).strip()
    return None

def _all_matches(patterns: list[re.Pattern], text: str) -> list[str]:
    out: list[str] = []
    for pat in patterns:
        for m in pat.finditer(text):
            out.append(m.group(1).strip())
    return out


def _best_amount(cands: list[str]) -> str | None:
    scored: list[tuple[float, str]] = []
    for c in cands:
        try:
            scored.append((float(_normalize_num(c)), c))
        except ValueError:
            continue
    if not scored:
        return cands[0] if cands else None
    return max(scored, key=lambda x: x[0])[1]


def _clean_vendor(v: str) -> str:
    v = re.sub(r"(?i)\b(?:tax|commercial|proforma)?\s*invoice\b[:\s-]*", " ", v)
    v = re.sub(r"\s+", " ", v).strip(" -:|,")
    return v




def _normalize_num(s: str) -> str:
    s = s.replace(",", "")
    if s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]
    return s


def _guess_vendor(tokens: list[OCRToken], img_w: int, img_h: int) -> str | None:
    """Pick the largest high-confidence text in the top 25% of the page."""
    top_band = img_h * 0.25
    candidates = [
        t
        for t in tokens
        if t.top < top_band and t.conf >= 40 and len(t.text) >= 3 and t.text.isalpha()
        or (t.top < top_band and t.conf >= 40 and len(t.text) >= 3)
    ]
    scored: list[tuple[float, str]] = []
    for t in candidates:
        low = t.text.lower()
        if low in VENDOR_STOP or low.isdigit():
            continue
        score = t.conf + 0.1 * t.width + (10 if t.text[0].isupper() else 0)
        scored.append((score, t.text))
    if not scored:
        return None
    scored.sort(reverse=True)
    # Merge nearby top tokens on same line
    return scored[0][1]


def _menu_items(tokens: list[OCRToken], img_w: int) -> list[str]:
    """Heuristic: mid-page lines that look like 'name  price'."""
    by_line: dict[tuple[int, int], list[OCRToken]] = {}
    for t in tokens:
        by_line.setdefault((t.block_num, t.line_num), []).append(t)
    items: list[str] = []
    price_re = re.compile(rf"^{CURRENCY}?{NUM}$")
    for key in sorted(by_line):
        line_toks = sorted(by_line[key], key=lambda x: x.left)
        texts = [t.text for t in line_toks]
        if len(texts) < 2:
            continue
        if price_re.match(texts[-1].replace(",", "")):
            name = " ".join(texts[:-1])
            if name and not re.search(r"total|tax|subtotal|change|cash", name, re.I):
                items.append(f"{name} {texts[-1]}")
    return items[:20]


class OCRRulesPipeline(BasePipeline):
    name = "ocr_rules"

    def extract(self, image: Image.Image) -> dict[str, Any]:
        tokens = run_ocr(image)
        text = tokens_to_text(tokens)
        w, h = image_size(image)

        total_cands = _all_matches(TOTAL_PATTERNS, text)
        total = _best_amount(total_cands) if total_cands else None
        subtotal = _first_match(SUBTOTAL_PATTERNS, text)
        tax_cands = _all_matches(TAX_PATTERNS, text)
        tax = _best_amount(tax_cands) if tax_cands else None
        date = _first_match(DATE_PATTERNS, text)
        invoice_number = _first_match(INVOICE_PATTERNS, text)
        buyer = _first_match(BUYER_PATTERNS, text)
        vendor = _guess_vendor(tokens, w, h)
        # Prefer multi-token company-like lines near top for invoices
        if vendor and len(vendor.split()) < 2:
            top = [tok for tok in tokens if tok.top < h * 0.2 and tok.conf >= 35 and len(tok.text) >= 3]
            # join consecutive top tokens on similar baseline
            if top:
                joined = " ".join(t.text for t in sorted(top, key=lambda x: (x.top, x.left))[:6])
                if len(joined) > len(vendor):
                    # avoid grabbing INVOICE title
                    if not re.search(r"(?i)^invoice\b", joined.strip()):
                        vendor = joined.strip()
        menu = _menu_items(tokens, w)

        # Keyword-adjacent fallback from OCR tokens (prefer largest nearby amount)
        if not total:
            lows = [tok.text.lower() for tok in tokens]
            cands = []
            for i, low in enumerate(lows):
                if "total" in low or low in {"tota", "tot", "amount"}:
                    for j in range(i + 1, min(i + 8, len(tokens))):
                        raw = tokens[j].text
                        cand = raw.replace(",", "")
                        if re.fullmatch(NUM, cand):
                            try:
                                cands.append((_normalize_num(cand), float(_normalize_num(cand))))
                            except ValueError:
                                cands.append((cand, 0.0))
            if cands:
                # Prefer values >= 100 (receipt totals in IDR) else max
                big = [c for c in cands if c[1] >= 100]
                total = max(big or cands, key=lambda x: x[1])[0]
        # Fallback: largest currency-looking number near bottom as total
        if not total:
            bottom = [tok for tok in tokens if tok.top > h * 0.55]
            nums = []
            for tok in bottom:
                cand = tok.text.replace(",", "")
                if re.fullmatch(NUM, cand):
                    nums.append(cand)
            if nums:
                try:
                    total = max(nums, key=lambda x: float(_normalize_num(x)))
                except ValueError:
                    total = nums[-1]

        fields: dict[str, Any] = {}
        if total:
            fields["total"] = _normalize_num(total)
        if subtotal:
            fields["subtotal"] = _normalize_num(subtotal)
        if tax:
            fields["tax"] = _normalize_num(tax)
        if date:
            fields["date"] = date
        if vendor:
            fields["vendor"] = _clean_vendor(vendor)
        if invoice_number:
            fields["invoice_number"] = invoice_number
        if buyer:
            fields["buyer"] = buyer.strip()
        if menu:
            fields["menu"] = " | ".join(menu)

        parse = {k: v for k, v in fields.items()}
        return {**fields, "parse": parse, "ocr_text": text, "n_tokens": len(tokens)}
