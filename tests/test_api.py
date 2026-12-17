from __future__ import annotations

import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.config import Settings
from app.main import create_app


class APITestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        settings = Settings(
            _env_file=None,
            data_dir=Path(self.tempdir.name),
            database_url="",
            llm_mode="extract",
            embed_provider="hash",
            vector_backend="local",
            min_score=0.08,
            api_key="",
            open_browser=False,
            web_search_enabled=False,
        )
        self.settings = settings
        self.app = create_app(settings)
        self.client = self.enterContext(TestClient(self.app))
        self.session = str(uuid4())

    def ask(self, question: str, session: str | None = None, mode: str = "agent"):
        response = self.client.post(
            "/api/chat",
            json={"question": question, "session_id": session or self.session, "mode": mode},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def upload_txt(self, name: str, text: str):
        return self.client.post(
            "/api/documents",
            files={"file": (name, text.encode("utf-8"))},
        )

    def test_examples_lifecycle_refusal_and_delete(self):
        response = self.client.post("/api/examples")
        self.assertEqual(response.status_code, 200, response.text)
        examples = response.json()
        self.assertEqual(len(examples), 3)
        self.assertTrue(all(not item["duplicate"] for item in examples))
        self.assertTrue(all(item["duplicate"] for item in self.client.post("/api/examples").json()))

        documents = self.client.get("/api/documents").json()
        self.assertEqual(len(documents), 3)
        travel = next(item for item in documents if "差旅" in item["filename"])

        result = self.ask("其他城市出差住宿费上限是多少？")
        self.assertIn("450", result["answer"])
        self.assertTrue(result["sources"])
        self.assertEqual(result["mode"], "fallback")
        self.assertTrue(any(source["filename"] == travel["filename"] for source in result["sources"]))

        result = self.ask("公司有几辆班车？")
        self.assertEqual(result["mode"], "refused")
        self.assertEqual(result["sources"], [])
        self.assertIn("不足", result["answer"])

        deleted = self.client.delete(f"/api/documents/{travel['id']}")
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(self.client.get(f"/api/documents/{travel['id']}").status_code, 405)
        self.assertEqual(len(self.client.get("/api/documents").json()), 2)

        result = self.ask("其他城市出差住宿费上限是多少？")
        self.assertNotIn("450", result["answer"])
        self.assertFalse(any(source["filename"] == travel["filename"] for source in result["sources"]))

    def test_annual_leave_ranking(self):
        self.client.post("/api/examples").raise_for_status()
        result = self.ask("年假申请需要提前几天？")
        self.assertIn("3 个工作日", result["answer"])
        self.assertEqual(result["sources"][0]["filename"], "员工休假制度.txt")
        follow_up = self.ask("那需要什么材料？", mode="rag")
        self.assertEqual(follow_up["mode"], "refused")
        self.assertEqual(follow_up["sources"], [])
        self.assertIn("不足", follow_up["answer"])

    def test_duplicate_upload_and_validation(self):
        first = self.upload_txt("制度.txt", "年假申请须提前 3 个工作日提交。")
        self.assertEqual(first.status_code, 200, first.text)
        self.assertFalse(first.json()["duplicate"])
        second = self.upload_txt("副本.txt", "年假申请须提前 3 个工作日提交。")
        self.assertEqual(second.status_code, 200, second.text)
        self.assertTrue(second.json()["duplicate"])
        self.assertEqual(len(self.client.get("/api/documents").json()), 1)

        for name, data in [("a.exe", b"test"), ("a.txt", b""), ("b.pdf", b"not a pdf")]:
            response = self.client.post("/api/documents", files={"file": (name, data)})
            self.assertIn(response.status_code, {400, 413, 422}, response.text)

        response = self.client.post(
            "/api/chat",
            json={"question": "   ", "session_id": self.session, "mode": "agent"},
        )
        self.assertEqual(response.status_code, 422)

    def test_pdf_page_number(self):
        writer = PdfWriter()
        writer.add_blank_page(400, 400)
        page = writer.add_blank_page(400, 400)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 14 Tf 20 300 Td (Travel budget is 450 yuan per night.) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        buffer = BytesIO()
        writer.write(buffer)

        response = self.client.post(
            "/api/documents",
            files={"file": ("policy.pdf", buffer.getvalue())},
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = self.ask("Travel budget 450 yuan")
        self.assertTrue(result["sources"])
        self.assertEqual(result["sources"][0]["page"], 2)

    def test_memory_history_isolation_and_clear(self):
        self.client.post("/api/examples").raise_for_status()
        first = self.ask("差旅报销的住宿费上限是多少？")
        self.assertIn("450", first["answer"])
        follow_up = self.ask("那报销需要提供哪些材料？", mode="rag")
        self.assertIn("电子发票", follow_up["answer"])
        self.assertIn("fallback", follow_up["mode"])

        history = self.client.get(f"/api/sessions/{self.session}/messages").json()
        self.assertEqual([item["role"] for item in history], ["user", "assistant", "user", "assistant"])
        self.assertIn("450", history[1]["content"])
        self.assertTrue(history[1]["sources"])

        other = str(uuid4())
        self.assertEqual(self.client.get(f"/api/sessions/{other}/messages").json(), [])
        self.ask("年假申请需要提前几天？", session=other)
        self.assertEqual(len(self.client.get(f"/api/sessions/{other}/messages").json()), 2)
        self.assertEqual(len(self.client.get(f"/api/sessions/{self.session}/messages").json()), 4)

        cleared = self.client.delete(f"/api/sessions/{self.session}")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(self.client.get(f"/api/sessions/{self.session}/messages").json(), [])

    def test_api_key_and_health(self):
        self.app.state.settings.api_key = "secret-for-test"
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        self.assertEqual(self.client.get("/api/documents").status_code, 401)
        response = self.client.get("/api/documents", headers={"X-API-Key": "secret-for-test"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

    def test_status_shape(self):
        status = self.client.get("/api/status").json()
        self.assertEqual(status["embedding"]["provider"], "hash")
        self.assertEqual(status["vector"]["backend"], "本地 SQLite 向量库")
        self.assertFalse(status["web_search"]["enabled"])
        self.assertFalse(status["web_search"]["available"])
        self.assertEqual(status["agent"]["tools"], [])
        self.assertEqual(status["documents"], 0)
        self.assertEqual(status["chunks"], 0)

    def test_calculator_safety(self):
        from app.agent import safe_calculate

        self.assertEqual(safe_calculate("450 * 5"), 2250)
        self.assertEqual(safe_calculate("(100 + 20) / 3"), 40)
        for expression in ["__import__('os')", "2 ** 100", "1 / 0", "abc"]:
            with self.assertRaises((ValueError, SyntaxError)):
                safe_calculate(expression)


if __name__ == "__main__":
    unittest.main()
