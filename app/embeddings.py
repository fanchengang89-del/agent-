"""Embedding backends.

The production option uses the Ollama embedding model (bge-m3 by default).
The deterministic hash encoder lets the project run offline for tests and a
zero-setup demo; it is *not* a semantic model and is labelled as such in the
UI/API.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable

import numpy as np
from langchain_core.embeddings import Embeddings

from .config import Settings
from .text_utils import lexical_terms


class HashEmbeddings(Embeddings):
    """Stable feature-hashing encoder over hashed terms.

    This is intentionally small and dependency-free.  It is useful to exercise
    every code path (semantic chunker, Milvus insert/search, rerank) without
    downloading a model, but it has no learned synonym understanding.
    """

    def __init__(self, dimension: int = 2048) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dimension, dtype=np.float32)
        for term in lexical_terms(text):
            digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimension
            # Signed hashing keeps collisions from always reinforcing each other.
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector.tolist()

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.embed_provider == "hash":
        return HashEmbeddings()

    # Imported lazily so the hash/local demo mode works even if the optional
    # Ollama client package is not installed in a stripped-down environment.
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(
        model=settings.embed_model,
        base_url=settings.ollama_base_url,
    )


def embedding_label(settings: Settings) -> str:
    if settings.embed_provider == "hash":
        return "hash-2048（离线演示编码）"
    return settings.embed_model
