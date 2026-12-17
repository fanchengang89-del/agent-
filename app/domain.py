"""Plain data structures exchanged between the storage and RAG layers."""

from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(slots=True)
class Candidate:
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    text: str
    vector_score: float
    rerank_score: float = 0.0

    def as_source(self) -> dict:
        # Keys match the API response model.  ``score`` is included for
        # compatibility with simple clients; rerank_score is the useful one.
        return {
            "source_type": "knowledge",
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "page": self.page,
            "text": self.text,
            "vector_score": round(self.vector_score, 4),
            "rerank_score": round(self.rerank_score, 4),
        }

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class ToolStep:
    tool: str
    arguments: dict
    observation: str = ""

    def as_dict(self) -> dict:
        return {
            "tool": self.tool,
            "arguments": self.arguments,
            "observation": self.observation,
        }
