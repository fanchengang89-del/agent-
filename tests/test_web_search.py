from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app.config import Settings
from app.errors import WebSearchError
from app.schemas import ChatResponse
from app.web_search import DeepSeekWebSearch


class DeepSeekWebSearchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.settings = Settings(
            _env_file=None,
            data_dir=Path(self.tempdir.name),
            web_search_enabled=True,
            web_search_api_key_env="FAN-API",
            web_search_base_url="https://api.deepseek.com",
            web_search_count=2,
            web_search_need_content=False,
            web_search_timeout=5,
        )

    @staticmethod
    def _payload():
        return {
            "results": [
                {
                    "rerank_score": 2.4,
                    "title": "DeepSeek 更新",
                    "url": "https://example.com/a",
                    "snippet": "更新摘要",
                    "summary": "更完整的更新说明。",
                    "site_name": "Example News",
                    "date": "2026-12-14T00:00:00+00:00",
                    "authority": 3,
                },
                {
                    "rerank_score": 1.8,
                    "title": "另一篇报道",
                    "url": "https://example.com/b",
                    "snippet": "另一条摘要",
                    "summary": "",
                    "site_name": None,
                    "date": None,
                    "authority": -1,
                },
                {
                    "rerank_score": 1.0,
                    "title": "重复链接",
                    "url": "https://example.com/a",
                    "snippet": "重复",
                    "summary": "重复",
                },
            ]
        }

    def test_request_shape_and_source_parsing(self):
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, json=self._payload())

        with patch.dict(os.environ, {"FAN-API": "test-secret-key"}):
            client = httpx.Client(transport=httpx.MockTransport(handler))
            self.addCleanup(client.close)
            search = DeepSeekWebSearch(self.settings, client=client)
            self.assertTrue(search.available)
            result = search.search("DeepSeek V4.1 更新", original_question="最近有什么更新？")

        self.assertEqual(captured["url"], "https://api.deepseek.com/v1/tools/search")
        self.assertEqual(captured["auth"], "Bearer test-secret-key")
        self.assertEqual(captured["body"]["query"], "DeepSeek V4.1 更新")
        self.assertEqual(captured["body"]["count"], 2)
        self.assertFalse(captured["body"]["need_content"])
        self.assertEqual(captured["body"]["ori_question"], "最近有什么更新？")
        self.assertEqual(len(result.sources), 2)
        first = result.sources[0]
        self.assertEqual(first["source_type"], "web")
        self.assertEqual(first["filename"], "DeepSeek 更新")
        self.assertEqual(first["url"], "https://example.com/a")
        self.assertEqual(first["text"], "更新摘要")
        self.assertEqual(first["summary"], "更完整的更新说明。")
        self.assertEqual(first["published_at"], "2026-12-14T00:00:00+00:00")
        self.assertEqual(first["site_name"], "Example News")
        self.assertEqual(first["search_score"], 2.4)
        self.assertEqual(first["authority"], 3)
        self.assertTrue(first["chunk_id"].startswith("web_"))
        second = result.sources[1]
        self.assertEqual(second["site_name"], "example.com")
        self.assertIsNone(second["published_at"])
        self.assertEqual(second["authority"], -1)

    def test_empty_results_are_valid(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"results": []})

        with patch.dict(os.environ, {"FAN-API": "test-secret-key"}):
            client = httpx.Client(transport=httpx.MockTransport(handler))
            self.addCleanup(client.close)
            result = DeepSeekWebSearch(self.settings, client=client).search("no results")
        self.assertEqual(result.sources, [])

    def test_missing_key_is_unavailable(self):
        with patch.dict(os.environ, {"FAN-API": ""}):
            search = DeepSeekWebSearch(self.settings)
        self.assertFalse(search.available)
        self.assertFalse(search.status()["available"])
        with self.assertRaises(WebSearchError):
            search.search("query")

    def test_web_sources_are_valid_chat_response_models(self):
        response = ChatResponse(
            answer="联网结果",
            mode="agent",
            session_id="session-1",
            sources=[
                {
                    "source_type": "web",
                    "filename": "Example",
                    "text": "摘要",
                    "url": "https://example.com/a",
                    "title": "Example",
                    "site_name": "Example",
                    "published_at": "2026-12-14T00:00:00+00:00",
                    "search_score": 2.4,
                    "authority": 3,
                }
            ],
        )
        self.assertEqual(response.sources[0].source_type, "web")
        self.assertEqual(response.sources[0].url, "https://example.com/a")
        self.assertIsNone(response.sources[0].vector_score)

    def test_error_message_does_not_leak_key(self):
        secret = "test-secret-should-not-leak"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": {"message": "invalid api key"}})

        with patch.dict(os.environ, {"FAN-API": secret}):
            client = httpx.Client(transport=httpx.MockTransport(handler))
            self.addCleanup(client.close)
            search = DeepSeekWebSearch(self.settings, client=client)
            with self.assertRaises(WebSearchError) as raised:
                search.search("query")
        self.assertIn("FAN-API", str(raised.exception))
        self.assertNotIn(secret, str(raised.exception))


if __name__ == "__main__":
    unittest.main()
