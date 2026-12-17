from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from app.config import Settings
from app.embeddings import HashEmbeddings
from app.storage import KnowledgeStore


class FakeMilvus:
    """Small in-memory stand-in for MilvusClient's minimal interface."""

    def __init__(self) -> None:
        self.collections: dict[str, dict] = {}

    def list_collections(self):
        return list(self.collections)

    def has_collection(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, collection_name: str, dimension: int, **kwargs):
        self.collections[collection_name] = {"dimension": dimension, "rows": {}}

    def insert(self, collection_name: str, data: list[dict]):
        rows = self.collections[collection_name]["rows"]
        for row in data:
            rows[row["id"]] = row["vector"]

    def delete(self, collection_name: str, ids: list[str]):
        rows = self.collections[collection_name]["rows"]
        for ident in ids:
            rows.pop(ident, None)

    def search(self, collection_name: str, data: list[list[float]], limit: int, **kwargs):
        query = data[0]
        rows = self.collections[collection_name]["rows"]
        scored = sorted(
            (
                (ident, sum(a * b for a, b in zip(vector, query)))
                for ident, vector in rows.items()
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        return [[{"id": ident, "distance": score} for ident, score in scored[:limit]]]

    def close(self):
        return None


class MilvusPathTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.settings = Settings(
            _env_file=None,
            data_dir=Path(self.tempdir.name),
            database_url="",
            llm_mode="extract",
            embed_provider="hash",
            vector_backend="milvus",
            api_key="",
            open_browser=False,
        )
        self.embeddings = HashEmbeddings()
        self.fake = FakeMilvus()
        with patch.object(KnowledgeStore, "_connect_milvus", return_value=self.fake):
            self.store = KnowledgeStore(self.settings, self.embeddings)
        self.addCleanup(self.store.close)

    def test_milvus_add_search_delete(self):
        texts = ["其他城市住宿费上限为每人每晚 450 元。", "年假申请须提前 3 个工作日。"]
        chunks = [Document(page_content=text) for text in texts]
        vectors = self.embeddings.embed_documents(texts)
        doc, duplicate = self.store.add_document(
            filename="制度.txt",
            sha256="sha-test-1",
            size_bytes=100,
            chunks=chunks,
            vectors=vectors,
            pages=[None, None],
        )
        self.assertFalse(duplicate)
        self.assertTrue(self.fake.has_collection(self.store.collection))
        self.assertEqual(self.store.stats()["chunks"], 2)

        results = self.store.search(
            self.embeddings.embed_query("其他城市住宿费上限"),
            limit=3,
        )
        self.assertIn("450", results[0].text)
        self.assertEqual(results[0].document_id, doc.id)

        self.store.add_message("session-1", "user", "测试问题")
        deleted = self.store.delete_document(doc.id)
        self.assertIsNotNone(deleted)
        self.assertEqual(self.store.stats()["chunks"], 0)
        self.assertEqual(self.store.stats()["messages"], 0)
        self.assertEqual(self.fake.collections[self.store.collection]["rows"], {})


if __name__ == "__main__":
    unittest.main()
