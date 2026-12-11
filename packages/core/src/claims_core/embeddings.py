"""Text embeddings for guideline retrieval (pgvector, 384 dimensions).

- FastEmbedder: BAAI/bge-small-en-v1.5 via fastembed (ONNX, CPU, no torch). Used by the worker.
- HashingEmbedder: deterministic hashed bag-of-words, no download. Used by tests, and as a
  fallback if fastembed isn't installed. Chunks record which embedder produced them (in their
  content hash), so switching embedders re-embeds everything.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Protocol

log = logging.getLogger(__name__)
DIMS = 384


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashingEmbedder:
    name = "hashing-v1"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * DIMS
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vec[h % DIMS] += 1.0 if (h >> 9) & 1 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class FastEmbedder:
    name = "bge-small-en-v1.5"

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        self._model: Any = TextEmbedding("BAAI/bge-small-en-v1.5")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(list(texts))]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    kind = os.environ.get("EMBEDDER", "auto")
    if kind in ("auto", "fastembed"):
        try:
            return FastEmbedder()
        except Exception as exc:  # fastembed missing or model not downloadable
            if kind == "fastembed":
                raise
            log.warning("fastembed unavailable (%s); using the hashing embedder", exc)
    return HashingEmbedder()
