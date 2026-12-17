"""Persistence layer: SQL metadata, chat memory, and the vector index.

SQLAlchemy owns document/chunk metadata and conversation messages.  Vectors
are stored either in Milvus (full mode) or in a SQLite BLOB (offline demo).
SQL is always the source of truth for chunk text and provenance.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
from sqlalchemy import (
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    create_engine,
    delete,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import Settings
from .domain import Candidate
from .errors import ConfigurationError

logger = logging.getLogger(__name__)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    size_bytes: Mapped[int] = mapped_column(Integer)
    chunk_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(Integer)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    text: Mapped[str] = mapped_column(Text)
    vector: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    meta_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class KbMeta(Base):
    __tablename__ = "kb_meta"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text)


def _normalise(vector: list[float]) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    if norm > 0:
        array /= norm
    return array


class KnowledgeStore:
    def __init__(self, settings: Settings, embeddings: object) -> None:
        self.settings = settings
        settings.ensure_data_dir()
        db_url = settings.resolved_database_url
        connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        try:
            self.engine = create_engine(
                db_url,
                pool_pre_ping=True,
                connect_args=connect_args,
                future=True,
            )
            Base.metadata.create_all(self.engine)
        except Exception as exc:  # noqa: BLE001 - surfaced as a clear config error
            raise ConfigurationError("无法初始化数据库，请检查 DATABASE_URL 和数据库服务。") from exc
        self.Session = sessionmaker(self.engine, expire_on_commit=False)
        self.embeddings = embeddings
        self.collection = settings.collection_name
        self._milvus = None
        if settings.vector_backend == "milvus":
            self._milvus = self._connect_milvus()
        self._check_index_signature()
        if self._milvus is not None:
            self._check_milvus_collection()

    # ------------------------------------------------------------------
    # lifecycle / configuration
    # ------------------------------------------------------------------
    def _connect_milvus(self):
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise ConfigurationError(
                "当前后端使用 Milvus，但未安装 pymilvus，请执行 pip install -r requirements.txt。"
            ) from exc
        kwargs: dict = {"uri": self.settings.milvus_uri, "timeout": 10}
        if self.settings.milvus_token:
            kwargs["token"] = self.settings.milvus_token
        if self.settings.milvus_db_name:
            kwargs["db_name"] = self.settings.milvus_db_name
        try:
            client = MilvusClient(**kwargs)
            client.list_collections()
            logger.info("Connected to Milvus at %s", self.settings.milvus_uri)
            return client
        except Exception as exc:  # noqa: BLE001
            raise ConfigurationError(
                "无法连接 Milvus。请确认已执行 docker compose up -d --wait，"
                "或先把 VECTOR_BACKEND 改为 local 使用离线向量库。"
            ) from exc

    @property
    def backend_label(self) -> str:
        return "Milvus" if self._milvus is not None else "本地 SQLite 向量库"

    @property
    def index_signature(self) -> str:
        dimension = getattr(self.embeddings, "dimension", "")
        return (
            f"{self.settings.vector_backend}:{self.settings.embed_provider}:"
            f"{self.settings.embed_model}:{self.collection}:{dimension}"
        )

    def _check_index_signature(self) -> None:
        with self.Session() as db:
            saved = db.get(KbMeta, "index_signature")
            docs = db.scalar(select(Document.id).limit(1))
            signature = self.index_signature
            if saved is None:
                if docs is not None:
                    raise ConfigurationError(
                        "检测到已有知识库数据，但缺少索引签名。请使用新的 DATA_DIR 重新初始化。"
                    )
                db.add(KbMeta(key="index_signature", value=signature))
                db.commit()
                return
            if saved.value != signature:
                if docs is not None:
                    raise ConfigurationError(
                        "Embedding 模型或向量后端已发生变化。索引空间不能混用，"
                        "请换一个空的数据目录，例如 DATA_DIR=./data-milvus。"
                    )
                saved.value = signature
                db.commit()

    def _check_milvus_collection(self) -> None:
        if self._milvus is None:
            return
        with self.Session() as db:
            has_docs = db.scalar(select(Document.id).limit(1)) is not None
        try:
            exists = self._milvus.has_collection(self.collection)
        except Exception as exc:  # noqa: BLE001
            raise ConfigurationError("Milvus 集合检查失败，请检查 Milvus 服务状态。") from exc
        if has_docs and not exists:
            raise ConfigurationError(
                f"Milvus 中找不到集合 {self.collection}，但 SQL 中已有知识库记录。"
                "请检查是否选错了 Milvus 实例或数据目录。"
            )

    def close(self) -> None:
        if self._milvus is not None:
            try:
                self._milvus.close()
            except Exception:  # noqa: BLE001
                logger.warning("关闭 Milvus 客户端时出现异常", exc_info=True)
            self._milvus = None
        self.engine.dispose()

    # ------------------------------------------------------------------
    # Milvus helpers
    # ------------------------------------------------------------------
    def _ensure_milvus_collection(self, dimension: int) -> None:
        if self._milvus is None:
            return
        if self._milvus.has_collection(self.collection):
            return
        self._milvus.create_collection(
            collection_name=self.collection,
            dimension=dimension,
            id_type="string",
            max_length=64,
            metric_type="COSINE",
            consistency_level="Strong",
            auto_id=False,
        )

    def _milvus_add(self, ids: list[str], vectors: list[list[float]]) -> None:
        if self._milvus is None or not ids:
            return
        self._ensure_milvus_collection(len(vectors[0]))
        for offset in range(0, len(ids), 128):
            batch_ids = ids[offset : offset + 128]
            batch_vectors = vectors[offset : offset + 128]
            rows = [{"id": ident, "vector": vector} for ident, vector in zip(batch_ids, batch_vectors)]
            self._milvus.insert(collection_name=self.collection, data=rows)

    def _milvus_delete(self, ids: list[str]) -> None:
        if self._milvus is None or not ids:
            return
        if not self._milvus.has_collection(self.collection):
            return
        for offset in range(0, len(ids), 512):
            self._milvus.delete(collection_name=self.collection, ids=ids[offset : offset + 512])

    # ------------------------------------------------------------------
    # documents
    # ------------------------------------------------------------------
    def list_documents(self) -> list[Document]:
        with self.Session() as db:
            statement = select(Document).order_by(Document.created_at.desc())
            return list(db.scalars(statement).all())

    def find_document_by_sha(self, sha256: str) -> Document | None:
        with self.Session() as db:
            return db.scalar(select(Document).where(Document.sha256 == sha256))

    def get_document(self, doc_id: str) -> Document | None:
        with self.Session() as db:
            return db.get(Document, doc_id)

    def add_document(
        self,
        filename: str,
        sha256: str,
        size_bytes: int,
        chunks: list,
        vectors: list[list[float]],
        pages: list[int | None],
    ) -> tuple[Document, bool]:
        """Persist a document and its vectors.

        Returns ``(document, duplicate)``.  Vectors are normalised once so the
        local dot-product and Milvus COSINE paths agree.
        """

        if len(chunks) != len(vectors) or len(chunks) != len(pages):
            raise ConfigurationError("向量数量与文本片段数量不一致。")

        with self.Session() as db:
            existing = db.scalar(select(Document).where(Document.sha256 == sha256))
            if existing is not None:
                return existing, True
            doc = Document(
                id=uuid4().hex,
                filename=filename,
                sha256=sha256,
                size_bytes=size_bytes,
                chunk_count=len(chunks),
            )
            db.add(doc)
            chunk_ids: list[str] = []
            normalised_vectors: list[list[float]] = []
            for position, (chunk, page, vector) in enumerate(zip(chunks, pages, vectors)):
                normalised = _normalise(vector).tolist()
                ident = uuid4().hex
                chunk_ids.append(ident)
                normalised_vectors.append(normalised)
                db.add(
                    Chunk(
                        id=ident,
                        document_id=doc.id,
                        position=position,
                        page=page,
                        text=chunk.page_content,
                        vector=(
                            _normalise(vector).tobytes()
                            if self._milvus is None
                            else None
                        ),
                    )
                )
            try:
                db.flush()
                self._milvus_add(chunk_ids, normalised_vectors)
                db.commit()
            except Exception as exc:  # noqa: BLE001
                db.rollback()
                try:
                    self._milvus_delete(chunk_ids)
                except Exception:  # noqa: BLE001
                    logger.warning("Milvus 回滚清理失败", exc_info=True)
                raise ConfigurationError("写入向量索引失败，文档未入库。") from exc
            return doc, False

    def delete_document(self, doc_id: str) -> Document | None:
        with self.Session() as db:
            doc = db.get(Document, doc_id)
            if doc is None:
                return None
            ids = list(db.scalars(select(Chunk.id).where(Chunk.document_id == doc.id)))
            if ids:
                try:
                    self._milvus_delete(ids)
                except Exception as exc:  # noqa: BLE001
                    raise ConfigurationError("删除 Milvus 向量失败，文档未删除。") from exc
            db.execute(delete(Chunk).where(Chunk.document_id == doc.id))
            db.delete(doc)
            # Chat memory could still contain text from a deleted confidential
            # document, so deletion clears all conversations as a precaution.
            db.execute(delete(ChatMessage))
            db.commit()
            return doc

    def clear_all_messages(self) -> None:
        with self.Session() as db:
            db.execute(delete(ChatMessage))
            db.commit()

    # ------------------------------------------------------------------
    # vector search
    # ------------------------------------------------------------------
    def search(self, query_vector: list[float], limit: int) -> list[Candidate]:
        if limit <= 0:
            return []
        query = _normalise(query_vector)
        if self._milvus is None:
            return self._local_search(query, limit)
        return self._milvus_search(query, limit)

    def _local_search(self, query: np.ndarray, limit: int) -> list[Candidate]:
        with self.Session() as db:
            rows = db.execute(
                select(Chunk, Document)
                .join(Document, Chunk.document_id == Document.id)
                .where(Chunk.vector.is_not(None))
            ).all()
            scored: list[tuple[float, Chunk, Document]] = []
            for chunk, doc in rows:
                if not chunk.vector:
                    continue
                vector = np.frombuffer(chunk.vector, dtype=np.float32)
                if vector.shape != query.shape:
                    continue
                scored.append((float(np.dot(vector, query)), chunk, doc))
            scored.sort(key=lambda item: item[0], reverse=True)
            selected = scored[:limit]
            return [
                Candidate(
                    chunk_id=chunk.id,
                    document_id=doc.id,
                    filename=doc.filename,
                    page=chunk.page,
                    text=chunk.text,
                    vector_score=score,
                )
                for score, chunk, doc in selected
            ]

    def _milvus_search(self, query: np.ndarray, limit: int) -> list[Candidate]:
        if self._milvus is None:
            return []
        try:
            if not self._milvus.has_collection(self.collection):
                return []
            matches = self._milvus.search(
                collection_name=self.collection,
                data=[query.tolist()],
                limit=limit,
                search_params={"metric_type": "COSINE"},
                consistency_level="Strong",
            )[0]
        except Exception as exc:  # noqa: BLE001
            raise ConfigurationError("Milvus 检索失败，请检查向量库服务。") from exc
        scores = {hit["id"]: float(hit["distance"]) for hit in matches}
        if not scores:
            return []
        with self.Session() as db:
            rows = db.execute(
                select(Chunk, Document)
                .join(Document, Chunk.document_id == Document.id)
                .where(Chunk.id.in_(list(scores)))
            ).all()
        by_id = {chunk.id: (chunk, doc) for chunk, doc in rows}
        results: list[Candidate] = []
        for ident, score in scores.items():
            pair = by_id.get(ident)
            if pair is None:
                continue
            chunk, doc = pair
            results.append(
                Candidate(
                    chunk_id=chunk.id,
                    document_id=doc.id,
                    filename=doc.filename,
                    page=chunk.page,
                    text=chunk.text,
                    vector_score=score,
                )
            )
        return results

    # ------------------------------------------------------------------
    # stats / messages
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        with self.Session() as db:
            docs = db.scalar(select(Document.id)) is not None
            doc_count = len(list(db.scalars(select(Document.id))))
            chunk_count = len(list(db.scalars(select(Chunk.id))))
            message_count = len(list(db.scalars(select(ChatMessage.id))))
        return {"documents": doc_count, "chunks": chunk_count, "messages": message_count, "has_documents": docs}

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict | None = None,
    ) -> None:
        with self.Session() as db:
            db.add(
                ChatMessage(
                    session_id=session_id,
                    role=role,
                    content=content,
                    meta_json=json.dumps(metadata, ensure_ascii=False) if metadata else None,
                )
            )
            db.commit()

    def list_messages(self, session_id: str, limit: int = 100) -> list[dict]:
        with self.Session() as db:
            rows = list(
                db.scalars(
                    select(ChatMessage)
                    .where(ChatMessage.session_id == session_id)
                    .order_by(ChatMessage.id.desc())
                    .limit(limit)
                ).all()
            )
        result: list[dict] = []
        for row in reversed(rows):
            metadata: dict = {}
            if row.meta_json:
                try:
                    loaded = json.loads(row.meta_json)
                    if isinstance(loaded, dict):
                        metadata = loaded
                except ValueError:
                    metadata = {}
            result.append(
                {
                    "id": row.id,
                    "role": row.role,
                    "content": row.content,
                    "sources": metadata.get("sources") or [],
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
            )
        return result

    def clear_session(self, session_id: str) -> None:
        with self.Session() as db:
            db.execute(delete(ChatMessage).where(ChatMessage.session_id == session_id))
            db.commit()

    def document_payload(self, doc: Document) -> dict:
        return {
            "id": doc.id,
            "filename": doc.filename,
            "chunk_count": doc.chunk_count,
            "size_bytes": doc.size_bytes,
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
        }
