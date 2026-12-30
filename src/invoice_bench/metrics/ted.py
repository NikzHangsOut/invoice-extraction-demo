"""Tree-edit-distance style accuracy used in the Donut paper for CORD.

We flatten nested parse trees to sorted (path, value) leaf pairs and compute
1 - (normalized Levenshtein over the serialized tree). This matches the
spirit of TED Acc. without requiring zss / APTED C extensions.
"""

from __future__ import annotations

import json
from typing import Any

from invoice_bench.utils.levenshtein import levenshtein


def flatten_parse(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Flatten a nested dict/list parse into sorted (key_path, value) leaves."""
    leaves: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in sorted(obj.items(), key=lambda x: str(x[0])):
            path = f"{prefix}.{k}" if prefix else str(k)
            leaves.extend(flatten_parse(v, path))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            path = f"{prefix}[{i}]"
            leaves.extend(flatten_parse(v, path))
    else:
        leaves.append((prefix, str(obj) if obj is not None else ""))
    return leaves


def _serialize(obj: Any) -> str:
    leaves = flatten_parse(obj)
    return json.dumps(leaves, ensure_ascii=False, separators=(",", ":"))


def tree_edit_distance_accuracy(gold: Any, pred: Any) -> float:
    """
    Normalized TED accuracy in [0, 1].

    Acc = max(0, 1 - edit_distance(serialize(gold), serialize(pred))
                    / max(len(serialize(gold)), 1))
    """
    g = _serialize(gold)
    p = _serialize(pred)
    if not g and not p:
        return 1.0
    dist = levenshtein(g, p)
    return max(0.0, 1.0 - dist / max(len(g), 1))
