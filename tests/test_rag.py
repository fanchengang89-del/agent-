from __future__ import annotations

import unittest

from app.domain import Candidate
from app.rag import HybridReranker
from app.service import QAService
from app.text_utils import (
    lexical_terms,
    meaningful_terms,
    needs_history,
    standalone_query,
    topic_matches,
)


def candidate(text: str, score: float = 0.5, ident: str = "c1") -> Candidate:
    return Candidate(
        chunk_id=ident,
        document_id="d1",
        filename="制度.txt",
        page=None,
        text=text,
        vector_score=score,
    )


class RetrievalTextTest(unittest.TestCase):
    def test_follow_up_query_carries_previous_topic(self):
        query = standalone_query(
            "那需要什么材料？",
            ["年假申请需要提前几天？"],
        )
        self.assertIn("年假申请", query)
        self.assertIn("需要什么材料", query)
        reference = standalone_query(
            "刚才说的标准是什么？",
            ["员工休假制度里年假怎么申请？"],
        )
        self.assertIn("员工休假制度", reference)
        self.assertIn("刚才说的标准", reference)

    def test_specific_follow_up_does_not_need_previous_topic(self):
        query = standalone_query(
            "那报销需要提供哪些材料？",
            ["差旅报销的住宿费上限是多少？"],
        )
        self.assertEqual(query, "报销需要提供哪些材料？")

    def test_history_only_for_follow_ups(self):
        self.assertTrue(needs_history("那需要什么材料？"))
        self.assertTrue(needs_history("刚才说的标准是什么？"))
        self.assertFalse(needs_history("年假申请需要提前几天？"))
        self.assertFalse(needs_history("差旅报销的住宿费上限是多少？"))

    def test_follow_up_topic_guard(self):
        self.assertFalse(
            topic_matches("那需要什么材料？", ["病假需要提供医院开具的诊断证明。"])
        )
        self.assertTrue(
            topic_matches("那报销需要提供哪些材料？", ["报销需要提供电子发票。"])
        )

    def test_generic_terms_are_removed_for_ranking(self):
        self.assertNotIn("需要", meaningful_terms("年假申请需要提前几天？"))
        self.assertIn("年假", meaningful_terms("年假申请需要提前几天？"))
        self.assertTrue(lexical_terms("Ollama 本地模型") >= {"ollama"})

    def test_idf_rerank_prefers_document_with_topic_term(self):
        reranker = HybridReranker(alpha=0.55)
        results = reranker.rerank(
            "年假申请需要提前几天？",
            [
                candidate("病假需要提供医院证明，事假需要提前申请。", 0.18, "sick"),
                candidate("员工年假申请须提前 3 个工作日提交。", 0.17, "annual"),
            ],
            top_n=2,
            min_score=0.0,
        )
        self.assertEqual(results[0].chunk_id, "annual")

    def test_repeated_answer_is_detected(self):
        repeated = "\n".join(["住宿费用的报销审批单"] * 8)
        self.assertTrue(QAService._looks_degenerate(repeated))
        self.assertFalse(
            QAService._looks_degenerate(
                "住宿费上限为每人每晚 600 元，其他城市为 450 元。"
            )
        )


if __name__ == "__main__":
    unittest.main()
