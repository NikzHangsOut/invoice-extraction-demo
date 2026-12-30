"""Base pipeline interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from PIL import Image


class BasePipeline(ABC):
    name: str = "base"

    @abstractmethod
    def extract(self, image: Image.Image) -> dict[str, Any]:
        """Return a flat dict of field -> value (and optional nested 'parse')."""

    def extract_timed(self, image: Image.Image) -> tuple[dict[str, Any], float]:
        import time

        t0 = time.perf_counter()
        out = self.extract(image)
        return out, (time.perf_counter() - t0) * 1000.0
