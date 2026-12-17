"""SQL-backed LangChain conversation memory.

``messages`` is deliberately windowed to the most recent turns so a long chat
does not overflow the local model context.  The full conversation remains in
SQL for the UI/history endpoint.
"""

from __future__ import annotations

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from .storage import KnowledgeStore


class SqlChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, store: KnowledgeStore, session_id: str, limit: int = 8) -> None:
        self.store = store
        self.session_id = session_id
        self.limit = max(0, limit)

    @property
    def messages(self) -> list[BaseMessage]:  # type: ignore[override]
        if self.limit <= 0:
            return []
        rows = self.store.list_messages(self.session_id, limit=self.limit)
        payload: list[BaseMessage] = []
        for row in rows:
            content = row["content"]
            if row["role"] == "user":
                payload.append(HumanMessage(content=content))
            elif row["role"] == "assistant":
                payload.append(AIMessage(content=content))
            elif row["role"] == "system":
                payload.append(SystemMessage(content=content))
        return payload

    def add_message(self, message: BaseMessage) -> None:
        if isinstance(message, HumanMessage):
            role = "user"
            content = message.content if isinstance(message.content, str) else str(message.content)
            metadata = None
        elif isinstance(message, AIMessage):
            role = "assistant"
            content = message.content if isinstance(message.content, str) else str(message.content)
            metadata = dict(message.additional_kwargs) if message.additional_kwargs else None
        elif isinstance(message, SystemMessage):
            role = "system"
            content = message.content if isinstance(message.content, str) else str(message.content)
            metadata = None
        else:
            return
        self.store.add_message(self.session_id, role, content, metadata)

    def add_turn(self, question: str, answer: str, sources: list[dict]) -> None:
        self.add_message(HumanMessage(content=question))
        self.add_message(
            AIMessage(
                content=answer,
                additional_kwargs={"sources": sources} if sources else {},
            )
        )

    def clear(self) -> None:
        self.store.clear_session(self.session_id)
