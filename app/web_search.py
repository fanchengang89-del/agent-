"""External web search through the DeepSeek Search API.

The API key is read from a process environment variable (``FAN-API`` by
default).  It is never copied into Settings, logs, conversation messages or
the project's .env file.  The API returns structured results, so this module can
expose a tool directly to the agent without a second LLM call.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx

from .config import Settings
from .errors import WebSearchError
from .text_utils import truncate

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class WebSearchResult:
    query: str
    sources: list[dict] = field(default_factory=list)


class DeepSeekWebSearch:
    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._client = client
        self.api_key = os.environ.get(settings.web_search_api_key_env, "").strip()
        self.enabled = bool(settings.web_search_enabled and self.api_key)
        self.endpoint = (
            settings.web_search_base_url.rstrip("/") + "/v1/tools/search"
        )

    @property
    def available(self) -> bool:
        return self.enabled

    def status(self) -> dict:
        return {
            "enabled": self.settings.web_search_enabled,
            "available": self.enabled,
            "provider": "DeepSeek Search API",
            "key_env": self.settings.web_search_api_key_env,
            "count": self.settings.web_search_count,
        }

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return truncate(response.text, 220)
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            return truncate(str(error.get("message") or ""), 220)
        if isinstance(error, str):
            return truncate(error, 220)
        return truncate(response.text, 220)

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        detail = self._error_detail(response)
        if response.status_code == 401:
            message = (
                "DeepSeek Search API 鉴权失败，请检查系统环境变量 "
                f"{self.settings.web_search_api_key_env} 中的 API Key。"
            )
        elif response.status_code == 402:
            message = "DeepSeek 账号余额不足，无法继续联网搜索。"
        elif response.status_code == 429:
            message = "DeepSeek Search API 请求过于频繁，请稍后重试。"
        elif response.status_code in {408, 504}:
            message = "DeepSeek 联网搜索超时，请稍后重试。"
        else:
            message = f"DeepSeek 联网搜索失败（HTTP {response.status_code}）：{detail}"
        raise WebSearchError(message)

    def _build_sources(self, items: list[dict]) -> list[dict]:
        limit = max(1, min(50, self.settings.web_search_count))
        sources: list[dict] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if not url or url in seen:
                continue
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                continue
            seen.add(url)
            title = str(item.get("title") or item.get("site_name") or parsed.netloc).strip()
            site_name = item.get("site_name")
            snippet = str(item.get("snippet") or "").strip()
            summary = str(item.get("summary") or "").strip()
            sources.append(
                {
                    "source_type": "web",
                    "chunk_id": "web_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:16],
                    "document_id": None,
                    "filename": title,
                    "page": None,
                    "text": truncate(snippet, 500),
                    "vector_score": None,
                    "rerank_score": None,
                    "url": url,
                    "title": title,
                    "site_name": str(site_name) if site_name else parsed.netloc,
                    "published_at": item.get("date"),
                    "summary": truncate(summary or snippet, 900),
                    "search_score": item.get("rerank_score"),
                    "authority": item.get("authority"),
                }
            )
            if len(sources) >= limit:
                break
        return sources

    def search(self, query: str, original_question: str | None = None) -> WebSearchResult:
        query = query.strip()
        if not query:
            raise WebSearchError("联网搜索 query 不能为空。")
        if not self.enabled:
            raise WebSearchError(
                "联网搜索未启用，或系统环境变量 "
                f"{self.settings.web_search_api_key_env} 中缺少 DeepSeek API Key。"
            )
        if len(query) > 10_000:
            query = query[:10_000]

        payload: dict = {
            "query": query,
            "count": max(1, min(50, self.settings.web_search_count)),
            "need_content": bool(self.settings.web_search_need_content),
        }
        if original_question:
            original_question = original_question.strip()
            if 1 <= len(original_question) <= 128:
                payload["ori_question"] = original_question

        try:
            if self._client is not None:
                response = self._client.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
            else:
                with httpx.Client(
                    timeout=self.settings.web_search_timeout,
                    follow_redirects=True,
                ) as client:
                    response = client.post(
                        self.endpoint,
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json=payload,
                    )
        except httpx.HTTPError as exc:
            logger.warning("连接 DeepSeek Search API 失败：%s", type(exc).__name__)
            raise WebSearchError(
                "无法连接 DeepSeek Search API，请检查网络或代理设置。"
            ) from exc

        self._raise_for_status(response)
        try:
            data = response.json()
        except ValueError as exc:
            raise WebSearchError("DeepSeek 联网搜索返回了无法解析的数据。") from exc
        items = data.get("results") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise WebSearchError("DeepSeek 联网搜索返回格式异常。")
        return WebSearchResult(query=query, sources=self._build_sources(items))
