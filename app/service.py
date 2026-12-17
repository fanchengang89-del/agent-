"""Application service: ingestion, conversation orchestration, and fallback."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import Counter
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
from langchain_core.messages import HumanMessage

from .agent import AgentRunner
from .config import Settings
from .embeddings import build_embeddings, embedding_label
from .errors import (
    ConfigurationError,
    FileTooLargeError,
    IngestionError,
    ModelUnavailableError,
    NotFoundError,
)
from .generation import DirectGenerator
from .memory import SqlChatMessageHistory
from .rag import DocumentProcessor, RAGRetriever
from .storage import KnowledgeStore
from .text_utils import needs_history, standalone_query, topic_matches
from .web_search import DeepSeekWebSearch

logger = logging.getLogger(__name__)

REFUSAL = "现有知识库资料不足以回答这个问题。"
FALLBACK_NOTICE = "本地大模型暂时不可用，已降级为知识库检索摘录。"


class QAService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.ensure_data_dir()
        self.lock = threading.RLock()
        self.embeddings = build_embeddings(settings)
        self.store = KnowledgeStore(settings, self.embeddings)
        self.processor = DocumentProcessor(settings, self.embeddings)
        self.retriever = RAGRetriever(settings, self.embeddings, self.store)
        self.chat_model = self._build_chat_model()
        self.direct_generator = (
            DirectGenerator(settings, self.chat_model) if self.chat_model is not None else None
        )
        self.web_search = DeepSeekWebSearch(settings)
        self.agent: AgentRunner | None = None
        if self.chat_model is not None:
            try:
                self.agent = AgentRunner(
                    settings=settings,
                    retriever=self.retriever,
                    store=self.store,
                    chat_model=self.chat_model,
                    web_search=self.web_search,
                )
            except Exception:  # noqa: BLE001 - keep the API usable in fallback mode
                logger.exception("初始化 ReAct Agent 失败，将只使用直接 RAG/摘录模式")
        self._health_lock = threading.Lock()
        self._models: list[str] | None = None
        self._health_checked_at = 0.0
        self._llm_available = False
        self._embedding_available = settings.embed_provider == "hash"
        self.refresh_health(force=True)

    def _build_chat_model(self):
        if self.settings.llm_mode == "extract":
            return None
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise ConfigurationError(
                "使用 LLM 模式需要安装 langchain-ollama，请执行 pip install -r requirements.txt。"
            ) from exc
        return ChatOllama(
            model=self.settings.chat_model,
            base_url=self.settings.ollama_base_url,
            temperature=self.settings.temperature,
            num_ctx=self.settings.num_ctx,
            num_predict=self.settings.num_predict,
            validate_model_on_init=False,
        )

    # ------------------------------------------------------------------
    # health / status
    # ------------------------------------------------------------------
    def _fetch_models(self) -> list[str] | None:
        try:
            response = httpx.get(
                f"{self.settings.ollama_base_url.rstrip('/')}/api/tags",
                timeout=2.5,
                trust_env=False,
            )
            response.raise_for_status()
            payload = response.json()
            models = []
            for item in payload.get("models", []):
                name = item.get("name") or item.get("model")
                if name:
                    models.append(str(name))
            return models
        except (httpx.HTTPError, ValueError, AttributeError):
            return None

    @staticmethod
    def _has_model(models: list[str], requested: str) -> bool:
        for model in models:
            base = model.split(":")[0]
            if model == requested or base == requested.split(":")[0]:
                return True
        return False

    def refresh_health(self, force: bool = False) -> None:
        if self.settings.llm_mode == "extract" and self.settings.embed_provider == "hash":
            self._llm_available = False
            self._embedding_available = True
            self._models = None
            return
        with self._health_lock:
            now = time.monotonic()
            if not force and now - self._health_checked_at < 10:
                return
            self._health_checked_at = now
            models = self._fetch_models()
            self._models = models
            if models is None:
                self._llm_available = False
                self._embedding_available = self.settings.embed_provider == "hash"
                return
            self._llm_available = self.settings.llm_mode == "ollama" and self._has_model(
                models, self.settings.chat_model
            )
            self._embedding_available = (
                self.settings.embed_provider == "hash"
                or self._has_model(models, self.settings.embed_model)
            )

    def status(self) -> dict:
        self.refresh_health()
        stats = self.store.stats()
        agent_enabled = self.agent is not None and self.settings.llm_mode == "ollama"
        return {
            "app": self.settings.app_name,
            "llm": {
                "mode": self.settings.llm_mode,
                "model": self.settings.chat_model,
                "available": self._llm_available,
            },
            "embedding": {
                "provider": self.settings.embed_provider,
                "model": embedding_label(self.settings),
                "available": self._embedding_available,
            },
            "vector": {
                "backend": self.store.backend_label,
                "collection": self.store.collection,
                "milvus": self.settings.vector_backend == "milvus",
            },
            "agent": {
                "enabled": agent_enabled,
                "framework": "LangChain ReAct (create_agent)",
                "tools": self.agent.tool_names if self.agent is not None else [],
            },
            "web_search": self.web_search.status(),
            "documents": stats["documents"],
            "chunks": stats["chunks"],
            "messages": stats["messages"],
        }

    # ------------------------------------------------------------------
    # documents
    # ------------------------------------------------------------------
    def list_documents(self) -> list[dict]:
        with self.lock:
            return [self.store.document_payload(doc) for doc in self.store.list_documents()]

    def ingest(self, filename: str, data: bytes) -> dict:
        safe_name = Path(filename or "unnamed").name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in {".pdf", ".txt"}:
            raise IngestionError("只支持 PDF 和 TXT 文档。")
        if len(safe_name) > 255:
            raise IngestionError("文件名不能超过 255 个字符。")
        limit = self.settings.max_upload_mb * 1024 * 1024
        if len(data) > limit:
            raise FileTooLargeError(f"单个文件不能超过 {self.settings.max_upload_mb} MB。")
        if not data:
            raise IngestionError("上传的文件为空。")

        digest = hashlib.sha256(data).hexdigest()
        with self.lock:
            existing = self.store.find_document_by_sha(digest)
            if existing is not None:
                payload = self.store.document_payload(existing)
                payload.update({"duplicate": True, "name": safe_name})
                return payload
            try:
                chunks = self.processor.load(data, safe_name)
                vectors = self.embeddings.embed_documents(
                    [chunk.page_content for chunk in chunks]
                )
                pages = [chunk.metadata.get("page") for chunk in chunks]
                doc, duplicate = self.store.add_document(
                    filename=safe_name,
                    sha256=digest,
                    size_bytes=len(data),
                    chunks=chunks,
                    vectors=vectors,
                    pages=pages,
                )
            except (IngestionError, FileTooLargeError):
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("文档入库失败：%s", safe_name)
                raise IngestionError(
                    "文档入库失败，请检查文档格式、Embedding 模型和向量库状态。"
                ) from exc
            payload = self.store.document_payload(doc)
            payload.update({"duplicate": duplicate, "name": safe_name})
            return payload

    def import_examples(self) -> list[dict]:
        folder = Path(__file__).resolve().parent.parent / "examples"
        results: list[dict] = []
        for path in sorted(folder.glob("*.txt")):
            results.append(self.ingest(path.name, path.read_bytes()))
        return results

    def delete_document(self, doc_id: str) -> str:
        with self.lock:
            deleted = self.store.delete_document(doc_id)
            if deleted is None:
                raise NotFoundError("文档不存在或已删除。")
            return deleted.id

    def history(self, session_id: str) -> list[dict]:
        return self.store.list_messages(session_id, limit=200)

    def clear_session(self, session_id: str) -> None:
        with self.lock:
            self.store.clear_session(session_id)

    # ------------------------------------------------------------------
    # conversation
    # ------------------------------------------------------------------
    def _memory(self, session_id: str) -> SqlChatMessageHistory:
        return SqlChatMessageHistory(
            self.store,
            session_id,
            limit=self.settings.history_messages,
        )

    def _fallback_answer(self, results: list[dict]) -> str:
        if not results:
            return REFUSAL
        return results[0]["text"]

    @staticmethod
    def _looks_degenerate(answer: str) -> bool:
        """Catch small-model repetition loops before they reach the user."""

        if len(answer) > 4000:
            return True
        lines = [line.strip() for line in answer.splitlines() if len(line.strip()) >= 8]
        if lines and max(Counter(lines).values()) >= 4:
            return True
        return False

    def chat(
        self,
        question: str,
        session_id: str | None = None,
        mode: str = "agent",
    ) -> dict:
        started = perf_counter()
        question = question.strip()
        session = session_id or str(uuid4())
        if mode not in {"agent", "rag"}:
            mode = "agent"
        history = self._memory(session)

        with self.lock:
            messages = history.messages
            fallback_reason: str | None = None

            if mode == "agent":
                if self.agent is not None:
                    agent_started = perf_counter()
                    try:
                        result = self.agent.run(question, messages)
                        if self.agent.should_try_web_fallback(question, result):
                            try:
                                web_result = self.agent.run(
                                    question,
                                    messages,
                                    force_web=True,
                                )
                                web_attempted = any(
                                    step.get("tool") == "search_web"
                                    for step in web_result.steps
                                )
                                if web_attempted:
                                    web_result.steps = result.steps + web_result.steps
                                    result = web_result
                                else:
                                    logger.warning("联网回退时 Agent 仍未调用 search_web")
                            except Exception:  # noqa: BLE001
                                logger.warning("联网回退执行失败", exc_info=True)
                        if self.agent.expects_tool(question) and not result.steps:
                            raise ModelUnavailableError(
                                "Agent 没有调用工具，已改用检索兜底。"
                            )
                        if self._looks_degenerate(result.answer):
                            raise ModelUnavailableError("Agent 回答出现重复退化，已改用检索兜底。")
                        elapsed = round((perf_counter() - agent_started) * 1000, 1)
                        return self._persist(
                            history=history,
                            question=question,
                            answer=result.answer,
                            sources=result.sources,
                            steps=result.steps,
                            mode="agent",
                            fallback_reason=None,
                            retrieval_ms=None,
                            generation_ms=elapsed,
                            started=started,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Agent 失败，降级到检索摘录：%s", exc)
                        fallback_reason = FALLBACK_NOTICE
                else:
                    fallback_reason = "当前配置未启用本地大模型，已返回知识库检索摘录。"

            previous_questions = [
                message.content
                for message in messages
                if isinstance(message, HumanMessage) and isinstance(message.content, str)
            ]
            retrieval_query = standalone_query(question, previous_questions)
            retrieval_started = perf_counter()
            try:
                results = self.retriever.search(retrieval_query)
            except Exception as exc:  # noqa: BLE001
                logger.exception("检索失败")
                if fallback_reason is None:
                    fallback_reason = "检索服务暂时不可用。"
                results = []
            retrieval_ms = round((perf_counter() - retrieval_started) * 1000, 1)
            if results and needs_history(question) and not topic_matches(
                question, [item.text for item in results]
            ):
                results = []
            source_dicts = [item.as_source() for item in results]

            if not results:
                return self._persist(
                    history=history,
                    question=question,
                    answer=REFUSAL,
                    sources=[],
                    steps=[],
                    mode="refused",
                    fallback_reason=fallback_reason,
                    retrieval_ms=retrieval_ms,
                    generation_ms=0.0,
                    started=started,
                )

            context = self.retriever.format_context(results)

            if mode == "rag" and self.direct_generator is not None:
                generation_started = perf_counter()
                try:
                    answer = self.direct_generator.generate(
                        question,
                        context,
                        messages if needs_history(question) else [],
                    )
                    if self._looks_degenerate(answer):
                        raise ModelUnavailableError("RAG 回答出现重复退化，已改用检索兜底。")
                    generation_ms = round((perf_counter() - generation_started) * 1000, 1)
                    return self._persist(
                        history=history,
                        question=question,
                        answer=answer,
                        sources=source_dicts,
                        steps=[],
                        mode="rag",
                        fallback_reason=None,
                        retrieval_ms=retrieval_ms,
                        generation_ms=generation_ms,
                        started=started,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("直接 RAG 生成失败，降级到摘录：%s", exc)
                    fallback_reason = fallback_reason or FALLBACK_NOTICE

            # Fallback path: the local model is disabled/unavailable, or the
            # requested agent/direct chain failed.  Return grounded excerpts.
            if fallback_reason is None:
                fallback_reason = "当前配置仅返回检索摘录。"
            return self._persist(
                history=history,
                question=question,
                answer=self._fallback_answer(source_dicts),
                sources=source_dicts,
                steps=[],
                mode="fallback",
                fallback_reason=fallback_reason,
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                started=started,
            )

    def _persist(
        self,
        *,
        history: SqlChatMessageHistory,
        question: str,
        answer: str,
        sources: list[dict],
        steps: list[dict],
        mode: str,
        fallback_reason: str | None,
        retrieval_ms: float | None,
        generation_ms: float,
        started: float,
    ) -> dict:
        history.add_turn(question, answer, sources)
        total_ms = round((perf_counter() - started) * 1000, 1)
        return {
            "answer": answer,
            "sources": sources,
            "steps": steps,
            "mode": mode,
            "fallback_reason": fallback_reason,
            "session_id": history.session_id,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "total_ms": total_ms,
        }

    def close(self) -> None:
        self.store.close()
