"""Document ingestion and the RAG retrieval pipeline."""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings
from .domain import Candidate
from .errors import IngestionError, RetrievalError
from .storage import KnowledgeStore
from .text_utils import (
    SENTENCE_SPLIT_PATTERN,
    clean_text,
    lexical_terms,
    meaningful_terms,
    split_sentences,
)

logger = logging.getLogger(__name__)


def _term_weights(query_terms: set[str], texts: list[str]) -> dict[str, float]:
    """IDF-style weights so common words do not dominate reranking."""

    count = len(texts)
    if count == 0 or not query_terms:
        return {}
    document_frequency: dict[str, int] = {}
    for text in texts:
        for term in query_terms & lexical_terms(text):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    weights: dict[str, float] = {}
    for term in query_terms:
        frequency = document_frequency.get(term, 0)
        if frequency:
            weights[term] = math.log((count + 1) / (frequency + 0.5)) + 1
    return weights


def _weighted_coverage(
    weights: dict[str, float],
    text_terms: set[str],
) -> float:
    total = sum(weights.values())
    if total <= 0:
        return 0.0
    return sum(weight for term, weight in weights.items() if term in text_terms) / total


class DocumentProcessor:
    """Load PDF/TXT with LangChain loaders and split them semantically."""

    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.semantic_splitter = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type=settings.semantic_breakpoint_type,
            breakpoint_threshold_amount=settings.semantic_breakpoint_amount,
            sentence_split_regex=SENTENCE_SPLIT_PATTERN,
        )
        self.fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.max_chunk_chars,
            chunk_overlap=min(settings.chunk_overlap_chars, settings.max_chunk_chars // 2),
            separators=["\n\n", "\n", "。", "！", "？", "；", ". ", " ", ""],
        )

    def load(self, data: bytes, filename: str) -> list[Document]:
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pdf", ".txt"}:
            raise IngestionError("只支持 PDF 和 TXT 文档。")
        if not data:
            raise IngestionError("上传的文件为空。")

        with TemporaryDirectory(prefix="agent-rag-") as folder:
            source = Path(folder) / f"source{suffix}"
            source.write_bytes(data)
            try:
                if suffix == ".pdf":
                    pages = PyPDFLoader(str(source)).load()
                else:
                    try:
                        pages = TextLoader(str(source), encoding="utf-8-sig").load()
                    except UnicodeDecodeError:
                        pages = TextLoader(str(source), encoding="gb18030").load()
            except Exception as exc:  # noqa: BLE001
                raise IngestionError(
                    "文档解析失败。PDF 请使用可复制文字的文件；TXT 请使用 UTF-8 或 GB18030 编码。"
                ) from exc

        total = sum(len(page.page_content) for page in pages)
        if total == 0:
            raise IngestionError("未从文档中提取到文字；扫描版 PDF 需要先做 OCR。")
        if total > self.settings.max_document_chars:
            raise IngestionError(
                f"单份文档最多 {self.settings.max_document_chars:,} 字符，请拆分后再上传。"
            )

        chunks: list[Document] = []
        for page_doc in pages:
            body = clean_text(page_doc.page_content)
            if not body:
                continue
            page_number = None
            if suffix == ".pdf":
                raw_page = page_doc.metadata.get("page")
                page_number = int(raw_page) + 1 if isinstance(raw_page, int) else None
            for part in self._semantic_split(body):
                text = part.strip()
                if text and lexical_terms(text):
                    chunks.append(
                        Document(
                            page_content=text,
                            metadata={"page": page_number, "chunk_index": len(chunks)},
                        )
                    )
        if not chunks:
            raise IngestionError("未提取到可检索的有效文本。")
        return chunks

    def _semantic_split(self, body: str) -> list[str]:
        # Read the long document in bounded windows so a single semantic
        # embedding call never becomes unreasonably large.
        parts: list[str] = []
        window_size = 6000
        for start in range(0, len(body), window_size):
            window = body[start : start + window_size].strip()
            if not window:
                continue
            text_parts: list[str]
            try:
                if len(split_sentences(window)) < 2:
                    text_parts = [window]
                else:
                    text_parts = self.semantic_splitter.split_text(window)
            except Exception:  # noqa: BLE001 - malformed text should still ingest
                logger.warning("语义切分失败，改用递归切分", exc_info=True)
                text_parts = [window]
            for part in text_parts:
                if len(part) > self.settings.max_chunk_chars:
                    parts.extend(self.fallback_splitter.split_text(part))
                elif part.strip():
                    parts.append(part.strip())
        return parts


class HybridReranker:
    """Rerank candidates by combining vector similarity and lexical coverage."""

    def __init__(self, alpha: float) -> None:
        self.alpha = max(0.0, min(1.0, alpha))

    def rerank(
        self,
        query: str,
        candidates: list[Candidate],
        top_n: int,
        min_score: float,
    ) -> list[Candidate]:
        query_terms = meaningful_terms(query) or lexical_terms(query)
        if not query_terms:
            return []
        weights = _term_weights(query_terms, [candidate.text for candidate in candidates])
        ranked: list[Candidate] = []
        for candidate in candidates:
            if candidate.vector_score < min_score:
                continue
            sentences = split_sentences(candidate.text)
            document_coverage = _weighted_coverage(weights, lexical_terms(candidate.text))
            sentence_coverage = (
                max(
                    _weighted_coverage(weights, lexical_terms(sentence))
                    for sentence in sentences
                )
                if sentences
                else 0.0
            )
            lexical_score = 0.4 * document_coverage + 0.6 * sentence_coverage
            vector_score = max(0.0, min(1.0, candidate.vector_score))
            hybrid = self.alpha * vector_score + (1 - self.alpha) * lexical_score
            ranked.append(replace(candidate, rerank_score=hybrid))
        ranked.sort(key=lambda item: (item.rerank_score, item.vector_score), reverse=True)
        return ranked[:top_n]


class ExtractiveCompressor:
    """Keep the best-matching sentence plus its immediate context."""

    def __init__(self, max_chars: int) -> None:
        self.max_chars = max_chars

    def compress(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]:
        query_terms = meaningful_terms(query) or lexical_terms(query)
        weights = _term_weights(query_terms, [candidate.text for candidate in candidates])
        compressed: list[Candidate] = []
        seen: set[str] = set()
        for candidate in candidates[:top_n]:
            excerpt = self._compress_one(weights, candidate.text)
            if not excerpt or excerpt in seen:
                continue
            seen.add(excerpt)
            compressed.append(replace(candidate, text=excerpt))
        return compressed

    def _compress_one(self, weights: dict[str, float], text: str) -> str:
        sentences = split_sentences(text)
        if len(sentences) <= 2:
            return text[: self.max_chars]
        scores = [
            _weighted_coverage(weights, lexical_terms(sentence))
            for sentence in sentences
        ]
        best_index = max(range(len(scores)), key=scores.__getitem__)
        if scores[best_index] == 0:
            return text[: self.max_chars]
        indexes = {best_index}
        # Neighbouring sentences usually carry the condition or exception
        # attached to the best matching sentence.
        for index in (best_index - 1, best_index + 1):
            if 0 <= index < len(sentences):
                indexes.add(index)
        excerpt = "".join(sentences[index] for index in sorted(indexes))
        return excerpt[: self.max_chars]


class RAGRetriever:
    def __init__(self, settings: Settings, embeddings: Embeddings, store: KnowledgeStore) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.store = store
        self.reranker = HybridReranker(settings.rerank_alpha)
        self.compressor = ExtractiveCompressor(settings.max_context_chars)

    def search(self, query: str, top_n: int | None = None) -> list[Candidate]:
        query = query.strip()
        if not query:
            return []
        try:
            vector = self.embeddings.embed_query(query)
        except Exception as exc:  # noqa: BLE001
            raise RetrievalError(
                "Embedding 调用失败，请检查 EMBED_PROVIDER 和 Ollama 模型。"
            ) from exc
        try:
            candidates = self.store.search(vector, self.settings.retrieve_top_k)
        except Exception as exc:  # noqa: BLE001 - avoid leaking storage internals
            if isinstance(exc, RetrievalError):
                raise
            raise RetrievalError("向量检索失败，请检查向量库配置。") from exc
        reranked = self.reranker.rerank(
            query,
            candidates,
            top_n=self.settings.rerank_top_n,
            min_score=self.settings.effective_min_score,
        )
        return self.compressor.compress(query, reranked, top_n or self.settings.context_top_n)

    @staticmethod
    def format_context(results: list[Candidate]) -> str:
        blocks: list[str] = []
        for index, item in enumerate(results, 1):
            location = f"，第 {item.page} 页" if item.page else ""
            blocks.append(
                f"[{index}] 来源：《{item.filename}》{location}\n{item.text}"
            )
        return "\n\n".join(blocks)
