"""Application configuration.

All settings can be supplied through environment variables or a local ``.env``
file.  The defaults intentionally work without any external service: the hash
encoder and the local vector index are a zero-setup demo mode.  Set
``EMBED_PROVIDER=ollama`` and ``VECTOR_BACKEND=milvus`` for the full stack used
in the resume project.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "知库 · AI Agent 智能问答助手"
    app_host: str = "127.0.0.1"
    app_port: int = 8765
    open_browser: bool = True
    api_key: str = ""

    data_dir: Path = PROJECT_ROOT / "data"
    database_url: str = ""

    # Ollama
    ollama_base_url: str = "http://127.0.0.1:11434"
    chat_model: str = "qwen2.5:1.5b"
    llm_mode: Literal["ollama", "extract"] = "ollama"
    num_ctx: int = 8192
    num_predict: int = 1024
    temperature: float = 0.0
    request_timeout: float = 180.0

    # Embedding / vector store
    embed_provider: Literal["hash", "ollama"] = "hash"
    embed_model: str = "bge-m3"
    vector_backend: Literal["local", "milvus"] = "local"
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_token: str = ""
    milvus_collection: str = "agent_rag"
    milvus_db_name: str = ""

    # Retrieval pipeline
    min_score: float | None = None
    retrieve_top_k: int = 12
    rerank_top_n: int = 5
    context_top_n: int = 3
    rerank_alpha: float = 0.55
    max_context_chars: int = 650

    # Chunking
    semantic_breakpoint_type: str = "percentile"
    semantic_breakpoint_amount: float = 80.0
    max_chunk_chars: int = 900
    chunk_overlap_chars: int = 100

    # Conversation / agent
    history_messages: int = 8
    agent_recursion_limit: int = 12
    agent_max_sources: int = 6

    # External web search (DeepSeek Search API)
    # The API key itself is read from the process environment, never from this
    # settings object or the project .env file.
    web_search_enabled: bool = True
    web_search_api_key_env: str = "FAN-API"
    web_search_base_url: str = "https://api.deepseek.com"
    web_search_count: int = 4
    web_search_need_content: bool = False
    web_search_timeout: float = 45.0

    # Upload limits
    max_upload_mb: int = 10
    max_document_chars: int = 200_000

    @field_validator("data_dir", mode="before")
    @classmethod
    def _resolve_data_dir(cls, value: object) -> Path:
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return "sqlite:///" + (self.data_dir / "kb.db").as_posix()

    @property
    def effective_min_score(self) -> float:
        if self.min_score is not None:
            return self.min_score
        # bge-m3 produces higher cosine similarity for related Chinese text than
        # the deterministic hash baseline.  Both values are configurable.
        return 0.35 if self.embed_provider == "ollama" else 0.12

    @property
    def collection_name(self) -> str:
        """A stable, Milvus-safe collection name for this embedding space."""

        digest = hashlib.sha1(
            f"{self.embed_provider}:{self.embed_model}".encode("utf-8")
        ).hexdigest()[:8]
        base = re.sub(r"[^a-zA-Z0-9_]", "_", self.milvus_collection)
        base = base.strip("_") or "agent_rag"
        return f"{base[:40]}_{digest}"

    def ensure_data_dir(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    return Settings()
