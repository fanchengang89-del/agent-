"""Direct RAG generation (used for ``mode=rag`` and graceful fallback)."""

from __future__ import annotations

from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from .config import Settings
from .errors import ModelUnavailableError
from .prompts import DIRECT_SYSTEM_PROMPT
from .text_utils import message_text


class DirectGenerator:
    def __init__(self, settings: Settings, chat_model: object) -> None:
        self.settings = settings
        self.chat_model = chat_model
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", DIRECT_SYSTEM_PROMPT),
                MessagesPlaceholder("history"),
                (
                    "human",
                    "【本轮检索资料】\n{context}\n\n【用户问题】\n{question}",
                ),
            ]
        )

    def generate(self, question: str, context: str, history: list[BaseMessage]) -> str:
        if self.chat_model is None:
            raise ModelUnavailableError("当前配置未启用本地大模型。")
        messages = self.prompt.format_messages(
            question=question,
            context=context,
            history=history or [],
        )
        try:
            response = self.chat_model.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            raise ModelUnavailableError("本地大模型调用失败，请确认 Ollama 服务和模型已就绪。") from exc
        answer = message_text(getattr(response, "content", ""))
        if not answer:
            raise ModelUnavailableError("本地大模型返回了空回答。")
        return answer
