from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from app.agent import AgentResult, AgentRunner
from app.config import Settings
from app.service import QAService
from app.web_search import WebSearchResult


class FakeWebSearch:
    available = True

    def __init__(self) -> None:
        self.queries: list[dict] = []

    def search(self, query: str, original_question: str | None = None) -> WebSearchResult:
        self.queries.append({"query": query, "original_question": original_question})
        return WebSearchResult(
            query=query,
            sources=[
                {
                    "source_type": "web",
                    "chunk_id": "web_test_1",
                    "document_id": None,
                    "filename": "DeepSeek 更新",
                    "page": None,
                    "text": "DeepSeek 更新了模型。",
                    "vector_score": None,
                    "rerank_score": None,
                    "url": "https://example.com/news",
                    "title": "DeepSeek 更新",
                    "site_name": "Example News",
                    "published_at": "2026-12-14T00:00:00+00:00",
                    "summary": "DeepSeek 更新了模型。",
                    "search_score": 2.2,
                    "authority": 3,
                }
            ],
        )


class ScriptedToolModel(FakeMessagesListChatModel):
    """Fake chat model that emits a scripted native tool call and final answer."""

    def bind_tools(self, tools: Any, **kwargs: Any):  # noqa: ANN401
        return self


class AgentRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.settings = Settings(
            _env_file=None,
            data_dir=Path(self.tempdir.name),
            database_url="",
            llm_mode="extract",
            embed_provider="hash",
            vector_backend="local",
            api_key="",
            open_browser=False,
            web_search_enabled=False,
        )
        self.service = QAService(self.settings)
        self.addCleanup(self.service.close)
        self.service.import_examples()
        self.runner = AgentRunner(
            settings=self.settings,
            retriever=self.service.retriever,
            store=self.service.store,
            chat_model=ScriptedToolModel(responses=[AIMessage(content="ok")]),
        )

    def test_react_loop_executes_search_and_collects_sources(self):
        model = ScriptedToolModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_knowledge_base",
                            "args": {"query": "差旅报销 住宿费上限"},
                            "id": "call_test_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content="根据《差旅报销制度.txt》，其他城市住宿费上限为每人每晚 450 元。"
                ),
            ]
        )
        runner = AgentRunner(
            settings=self.settings,
            retriever=self.service.retriever,
            store=self.service.store,
            chat_model=model,
        )
        result = runner.run("差旅报销的住宿费上限是多少？", history=[])
        self.assertIn("450", result.answer)
        self.assertEqual(result.steps[0]["tool"], "search_knowledge_base")
        self.assertEqual(result.steps[0]["arguments"]["query"], "差旅报销 住宿费上限")
        self.assertIn("来源", result.steps[0]["observation"])
        self.assertTrue(result.sources)
        self.assertTrue(any(source["filename"] == "差旅报销制度.txt" for source in result.sources))

    def test_tool_hint_and_history_scope(self):
        self.assertEqual(
            self.runner._tool_hint("你好"),
            "这是简单寒暄，可以直接回答，不需要调用工具。",
        )
        self.assertIn("list_knowledge_documents", self.runner._tool_hint("知识库有哪些文档？"))
        self.assertIn("calculator", self.runner._tool_hint("计算 450 * 5"))
        self.assertIn("年假申请", self.runner._tool_hint("那需要什么材料？", ["年假申请需要提前几天？"]))
        self.assertFalse(self.runner.expects_tool("你好"))
        self.assertTrue(self.runner.expects_tool("差旅报销的住宿费上限是多少？"))

    def test_web_search_tool_routing_and_sources(self):
        fake = FakeWebSearch()
        web_runner = AgentRunner(
            settings=self.settings,
            retriever=self.service.retriever,
            store=self.service.store,
            chat_model=ScriptedToolModel(responses=[AIMessage(content="ok")]),
            web_search=fake,
        )
        self.assertIn("search_web", web_runner.tool_names)
        self.assertIn("search_knowledge_base", web_runner.tool_names)
        self.assertIn("search_web", web_runner._tool_hint("联网搜索一下 DeepSeek V4.1 最近更新"))
        self.assertIn("search_web", web_runner._tool_hint("今天上海天气怎么样？"))
        self.assertIn("search_knowledge_base", web_runner._tool_hint("差旅报销的住宿费上限是多少？"))
        self.assertIn(
            "search_web",
            web_runner._tool_hint("什么是 RAG？", [], force_web=True),
        )

        kb_only = AgentResult(
            answer="没有找到",
            sources=[],
            steps=[{"tool": "search_knowledge_base", "arguments": {"query": "q"}, "observation": ""}],
        )
        self.assertTrue(web_runner.should_try_web_fallback("什么是 RAG？", kb_only))
        self.assertFalse(web_runner.should_try_web_fallback("公司有几辆班车？", kb_only))
        self.assertFalse(self.runner.should_try_web_fallback("什么是 RAG？", kb_only))

        model = ScriptedToolModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_web",
                            "args": {"query": "联网搜索 DeepSeek V4.1 最近更新"},
                            "id": "call_web_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="根据联网搜索结果，DeepSeek 更新了模型。"),
            ]
        )
        runner = AgentRunner(
            settings=self.settings,
            retriever=self.service.retriever,
            store=self.service.store,
            chat_model=model,
            web_search=fake,
        )
        result = runner.run("联网搜索一下 DeepSeek V4.1 最近更新", history=[])
        self.assertIn("DeepSeek", result.answer)
        self.assertEqual(result.steps[0]["tool"], "search_web")
        self.assertIn("URL：https://example.com/news", result.steps[0]["observation"])
        self.assertTrue(result.sources)
        self.assertEqual(result.sources[0]["source_type"], "web")
        self.assertEqual(result.sources[0]["url"], "https://example.com/news")
        self.assertEqual(fake.queries[0]["query"], "DeepSeek V4.1 最近更新")
        self.assertEqual(fake.queries[0]["original_question"], "联网搜索一下 DeepSeek V4.1 最近更新")


if __name__ == "__main__":
    unittest.main()
