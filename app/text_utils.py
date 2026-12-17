"""Small, dependency-free text helpers shared by retrieval and tests."""

from __future__ import annotations

import re
from collections.abc import Iterable

# Sentence boundaries suited to Chinese punctuation and English periods.
# The same pattern is handed to SemanticChunker so chunking and compression
# agree on what a sentence is.
SENTENCE_SPLIT_PATTERN = r"(?<=[。！？；!?;])\s*|(?<=\.)\s+|\n+"
_SENTENCE_RE = re.compile(SENTENCE_SPLIT_PATTERN)
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_FOLLOW_UP_RE = re.compile(
    r"^(那|它|这个|那个|该|上述|其中|还有|另外|具体|然后|接着|"
    r"需要什么|要什么|多久|多少|哪种|哪里|谁|为什么|怎么办|如何|怎么|"
    r"可以吗|是否|有没有|还要|还要提供)"
)
_FOLLOW_UP_LEAD_RE = re.compile(
    r"^(?:那么|那|这个|那个|它|上述|其中|还有|另外|然后|接着)[，,。.\s]*"
)

_ENGLISH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what",
    "when", "where", "which", "who", "why", "with",
}
# Function-word/interrogative bigrams that add little value when ranking
# sentence relevance.  Domain words such as "年假", "报销", "材料" and "上限"
# are deliberately kept: they often distinguish the right sentence.
_GENERIC_QUERY_TERMS = {
    "需要", "要什", "什么", "么材", "哪些", "些材", "提供", "供哪", "哪个", "怎么",
    "如何", "多少", "少钱", "少呢", "多久", "久呢", "几天", "天呢", "几个", "一下",
    "请问", "可以", "以吗", "是否", "是不", "不是", "有没", "没有", "还要", "还要",
    "另外", "具体", "说明", "介绍", "告诉", "知道", "时候", "哪里", "为什", "为什么",
    "前几", "的多", "是多少", "是多",
    "可以吗", "有没有", "是不是", "做什么", "怎么办", "怎么样", "有什么用", "有哪些",
    "有什么", "什么样", "多少天", "多长时间", "什么时候",
}


def clean_text(text: str) -> str:
    """Remove NULs and normalise line endings without destroying structure."""

    return text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()


def split_sentences(text: str) -> list[str]:
    """Split Chinese/English text into non-empty sentences."""

    if not text or not text.strip():
        return []
    parts = [part.strip() for part in _SENTENCE_RE.split(text)]
    return [part for part in parts if part]


def lexical_terms(text: str) -> set[str]:
    """Return terms used for the lightweight lexical half of hybrid rerank.

    Chinese is represented by character bigrams, which works reasonably well
    without a word-segmentation dependency.  ASCII words are kept verbatim.
    """

    terms: set[str] = set()
    for token in _TOKEN_RE.findall(text.lower()):
        if token.isascii():
            if token not in _ENGLISH_STOPWORDS:
                terms.add(token)
            continue
        if len(token) == 1:
            terms.add(token)
            continue
        terms.update(token[i : i + 2] for i in range(len(token) - 1))
    return terms


def meaningful_terms(text: str) -> set[str]:
    """Query terms with generic interrogative/process words removed."""

    return lexical_terms(text) - _GENERIC_QUERY_TERMS


def topic_matches(question: str, texts: Iterable[str]) -> bool:
    """Whether at least one retrieved excerpt mentions a current-question topic.

    Used only for follow-ups: when the current question is generic (for
    example "那需要什么材料？"), a search dominated by the previous topic must
    not be allowed to silently answer with an unrelated procedure.  If the
    current question has no topic terms at all, we cannot make this judgement
    and return True.
    """

    terms = meaningful_terms(question)
    if not terms:
        return True
    return any(terms & lexical_terms(text) for text in texts)


_REFERENCE_RE = re.compile(
    r"(刚才|刚刚|之前|前面|上面|上文|前文|前述|它|这个|那个|上述|该制度|该规定|该项)"
)


def is_follow_up(question: str) -> bool:
    return bool(_FOLLOW_UP_RE.search(question.strip()))


def needs_history(question: str) -> bool:
    """Whether a turn should see earlier messages (follow-up or reference)."""

    return is_follow_up(question) or bool(_REFERENCE_RE.search(question.strip()))


def standalone_query(question: str, previous_user_questions: list[str]) -> str:
    """Heuristic query expansion for direct-RAG fallback / direct mode.

    The Agent normally rewrites its own tool query.  When a caller selects the
    non-agent RAG endpoint we still need a follow-up such as "那需要什么材料"
    to carry the previous topic into retrieval.
    """

    question = question.strip()
    if not previous_user_questions or not needs_history(question):
        return question
    stripped = _FOLLOW_UP_LEAD_RE.sub("", question).strip() or question
    topic = previous_user_questions[-1].strip()
    # "报销需要提供哪些材料" already names the topic and can be retrieved on
    # its own.  "需要什么材料", "那多久呢" and "刚才说的标准" must inherit the
    # previous topic.  Explicit references always inherit the topic.
    if (
        not _REFERENCE_RE.search(stripped)
        and len(lexical_terms(stripped)) >= 4
        and meaningful_terms(stripped) & meaningful_terms(topic)
    ):
        return stripped
    if not topic or topic == question:
        return question
    return f"{topic}\n{stripped}"


def message_text(content: object) -> str:
    """Normalise LangChain message content, including content-block lists."""

    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        pieces: list[str] = []
        for block in content:
            if isinstance(block, str):
                pieces.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if isinstance(text, str):
                    pieces.append(text)
        return "\n".join(pieces).strip()
    if content is None:
        return ""
    return str(content).strip()


def truncate(text: str, limit: int, suffix: str = "…") -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(suffix))].rstrip() + suffix
