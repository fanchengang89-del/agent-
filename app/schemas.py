"""Pydantic request/response models for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SourceOut(BaseModel):
    source_type: Literal["knowledge", "web"] = "knowledge"
    chunk_id: str | None = None
    document_id: str | None = None
    filename: str | None = None
    page: int | None = None
    text: str = ""
    vector_score: float | None = None
    rerank_score: float | None = None
    url: str | None = None
    title: str | None = None
    site_name: str | None = None
    published_at: str | None = None
    search_score: float | None = None
    authority: int | None = None


class ToolStepOut(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    observation: str = ""


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=1000)
    session_id: UUID | None = None
    mode: Literal["agent", "rag"] = "agent"

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("问题不能为空")
        return value


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceOut] = Field(default_factory=list)
    steps: list[ToolStepOut] = Field(default_factory=list)
    mode: Literal["agent", "rag", "fallback", "refused"]
    fallback_reason: str | None = None
    session_id: str
    retrieval_ms: float | None = None
    generation_ms: float = 0.0
    total_ms: float = 0.0


class DocumentOut(BaseModel):
    id: str
    filename: str
    chunk_count: int
    size_bytes: int
    created_at: str | None = None


class UploadOut(DocumentOut):
    name: str | None = None
    duplicate: bool = False


class MessageOut(BaseModel):
    id: int
    role: Literal["user", "assistant", "system"]
    content: str
    sources: list[SourceOut] = Field(default_factory=list)
    created_at: str | None = None


class DeleteOut(BaseModel):
    deleted: str


class ClearOut(BaseModel):
    cleared: bool
    session_id: str
