"""Generate fictional, intentionally non-identifying OCR inputs in memory."""

from __future__ import annotations

from decimal import Decimal
from PIL import Image, ImageDraw, ImageFont

CASES = [
    ("invoice", "12.00", "1.20"),
    ("receipt", "8.40", "0.84"),
    ("invoice", "21.00", "2.10"),
    ("receipt", "4.50", "0.45"),
    ("invoice", "16.30", "1.63"),
    ("receipt", "13.50", "1.35"),
]

def make_case(kind: str, subtotal: str, tax: str) -> tuple[Image.Image, dict[str, str]]:
    """Create a fictional document without customer, address, contact, or ID fields."""
    if kind not in {"invoice", "receipt"}:
        raise ValueError("Expected invoice or receipt")
    total = format(Decimal(subtotal) + Decimal(tax), ".2f")
    w, h = (1024, 1200) if kind == "invoice" else (768, 1200)
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=40)
    line_font = ImageFont.load_default(size=31)
    draw.text((40, 30), "DEMO VENDOR", fill="black", font=font)
    draw.text((40, 100), f"SYNTHETIC {kind.upper()}", fill="black", font=line_font)
    draw.text((40, 175), "Date: 2099-01-01", fill="black", font=line_font)
    draw.line((40, 255, w-40, 255), fill="black", width=4)
    draw.text((40, 315), "Sample item", fill="black", font=line_font)
    draw.text((w-210, 315), subtotal, fill="black", font=line_font)
    draw.line((40, 700, w-40, 700), fill="black", width=4)
    draw.text((40, 760), f"Subtotal {subtotal}", fill="black", font=line_font)
    draw.text((40, 840), f"Tax {tax}", fill="black", font=line_font)
    draw.text((40, 950), f"Total {total}", fill="black", font=font)
    draw.text((40, 1090), "FICTIONAL - NOT A REAL DOCUMENT", fill="black", font=line_font)
    return img, {"total": total, "subtotal": subtotal, "tax": tax, "date": "2099-01-01", "vendor": "DEMO VENDOR"}

def training_cases() -> list[tuple[Image.Image, dict[str, str]]]:
    return [make_case(*case) for case in CASES[:4]]

def holdout_cases() -> list[tuple[Image.Image, dict[str, str]]]:
    return [make_case(*case) for case in CASES[4:]]
