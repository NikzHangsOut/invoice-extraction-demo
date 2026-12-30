"""Field-level precision / recall / F1 for key-value extraction."""

from __future__ import annotations

import re
from typing import Any


_CURR = re.compile(
    r"(?<![a-z])(?:[$€£¥]|rp\.?|usd|eur|gbp|idr|sgd|inr|aud|cad)(?![a-z])\s*",
    re.I,
)
# Longest-first: grouped thousands, then decimals, then integers
_NUM = re.compile(
    r"(?<![0-9])(\d{1,3}(?:,\d{3})+\.\d{1,2}|\d{1,3}(?:,\d{3})+|\d+\.\d{1,3}|\d+)(?![0-9])"
)


def normalize_value(value: Any) -> str:
    """Lowercase, strip currency codes/symbols, normalize thousands separators."""
    if value is None:
        return ""
    s = str(value).lower().strip()
    s = _CURR.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    compact = s.replace(" ", "")
    nums = _NUM.findall(compact) or _NUM.findall(s)
    if nums:
        cands: list[tuple[float, str]] = []
        for n in nums:
            try:
                cands.append((float(n.replace(",", "")), n))
            except ValueError:
                continue
        if cands:
            big = [c for c in cands if c[0] >= 20 or len(re.sub(r"[.,]", "", c[1])) >= 4]
            pick = max(big or cands, key=lambda x: (x[0], len(x[1])))[1]
        else:
            pick = max(nums, key=len)
        compact_num = pick
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?", compact_num):
            if "." in compact_num:
                body, dec = compact_num.rsplit(".", 1)
                return body.replace(",", "") + "." + dec
            return compact_num.replace(",", "")
        # Indonesian-style thousands 60.000
        if re.fullmatch(r"\d{1,3}\.\d{3}", compact_num):
            return compact_num.replace(".", "")
        return compact_num.replace(",", "")
    return re.sub(r"[^a-z0-9]+", "", s)


def values_match(gold: Any, pred: Any) -> bool:
    g = normalize_value(gold)
    p = normalize_value(pred)
    if not g or not p:
        return False
    if g == p:
        return True
    try:
        gf, pf = float(g), float(p)
        return abs(gf - pf) < 1e-2 * max(1.0, abs(gf)) or abs(gf - pf) < 0.02
    except ValueError:
        if len(g) >= 4 and len(p) >= 4 and (g in p or p in g):
            return True
        # OCR often confuses O/0 and I/1 in invoice identifiers
        g2 = g.replace("o", "0").replace("i", "1").replace("l", "1")
        p2 = p.replace("o", "0").replace("i", "1").replace("l", "1")
        if g2 == p2 or (len(g2) >= 4 and len(p2) >= 4 and (g2 in p2 or p2 in g2)):
            return True
        return False


def field_level_f1(
    gold: dict[str, Any],
    pred: dict[str, Any],
    fields: list[str] | None = None,
    gold_only: bool = True,
) -> dict[str, float]:
    if fields is None:
        fields = sorted(set(gold) | set(pred))
    tp = fp = fn = 0
    per_field: dict[str, dict[str, int]] = {}
    for f in fields:
        g_raw = gold.get(f, "")
        p_raw = pred.get(f, "")
        g = normalize_value(g_raw)
        p = normalize_value(p_raw)
        stats = {"tp": 0, "fp": 0, "fn": 0}
        if gold_only and not g:
            per_field[f] = stats
            continue
        if not g and not p:
            per_field[f] = stats
            continue
        if g and p and values_match(g_raw, p_raw):
            tp += 1
            stats["tp"] = 1
        else:
            if p:
                fp += 1
                stats["fp"] = 1
            if g:
                fn += 1
                stats["fn"] = 1
        per_field[f] = stats
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "per_field": per_field,  # type: ignore[dict-item]
    }
