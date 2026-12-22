"""Embedding models. The hashing one needs no download and exists for tests only."""

import hashlib
from typing import Protocol

import numpy as np

from .text import normalise


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray: ...


class E5Embedder:
    """Multilingual E5. It was trained with 'query:' and 'passage:' prefixes, so we add them."""

    def __init__(self, model: str = "intfloat/multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer

        self.name = model.split("/")[-1]
        self._model = SentenceTransformer(model)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        prefix = "query: " if is_query else "passage: "
        return self._model.encode([prefix + t for t in texts], normalize_embeddings=True)


class HashingEmbedder:
    """Character trigram counts hashed into a vector. Knows spelling, not meaning."""

    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            padded = f" {normalise(text)} "
            for i in range(len(padded) - 2):
                digest = hashlib.md5(padded[i : i + 3].encode()).digest()
                out[row, int.from_bytes(digest[:4], "little") % self.dim] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def make_embedder(name: str) -> Embedder:
    return HashingEmbedder() if name == "hashing" else E5Embedder(name)
