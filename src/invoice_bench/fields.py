"""Canonical field names shared across pipelines and metrics."""

from __future__ import annotations

# Fields we try to extract from receipts (CORD-style) and invoices (FATURA-style).
CORD_FIELDS = [
    "menu",
    "total",
    "subtotal",
    "tax",
    "date",
    "vendor",
]

FATURA_FIELDS = [
    "invoice_number",
    "date",
    "vendor",
    "total",
    "tax",
    "buyer",
]

# Mapping from CORD gt_parse keys to our canonical names
CORD_KEY_MAP = {
    "menu": "menu",
    "total": "total",
    "sub_total": "subtotal",
    "subtotal": "subtotal",
    "tax": "tax",
    "date": "date",
    "store": "vendor",
    "company": "vendor",
}
