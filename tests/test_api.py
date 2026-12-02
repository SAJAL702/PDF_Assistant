"""Offline HTTP and RAG integration tests with controlled model boundaries.

The real extraction, chunking, SQLite retrieval, prompting, and API code run.
Model vectors and Ollama HTTP responses are deterministic test doubles, so these
tests do not claim to measure real MiniLM retrieval or Llama answer quality.
"""

import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import httpx
import numpy as np

from app.config import Settings
from app.errors import AppError
from app.ingest import DemoTokenizer
from app.llm import NO_EVIDENCE, OllamaClient, fit_sources, make_messages
from app.main import create_app
from app.service import RAGService
from test_core import pdf_bytes


class DeterministicEmbedder:
    """A small test vocabulary; this is deliberately not a real embedding model."""

    tokenizer = DemoTokenizer()
    max_sequence_length = 256

    def __init__(self):
        self.calls = []
        self.loaded = False

    def encode(self, texts):
        self.loaded = True
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            text = text.lower()
            if any(word in text for word in ("payment", "invoice", "due")):
                vectors.append([1.0, 0.0, 0.0])
            elif any(word in text for word in ("termination", "terminate", "notice")):
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


class ForbiddenModel:
    """Any attempt to touch a real-model boundary fails the demo-mode test."""

    def __getattr__(self, name):
        raise AssertionError(f"Demo mode must not access model attribute {name!r}")


class TestAPIIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.settings = Settings(data_dir=Path(self.temp.name), max_upload_mb=1)
        self.embedder = DeterministicEmbedder()
        self.answer = "Invoices are due within 30 days. [S1]"
        self.retry_answer = None
        self.chat_requests = []
        self.llm = OllamaClient("http://127.0.0.1:11434", "llama3.2:3b",
                                transport=httpx.MockTransport(self.ollama_response))
        self.service = RAGService(self.settings, embedder=self.embedder, llm=self.llm)
        self.client = TestClient(create_app(self.settings, service=self.service),
                                 base_url="http://127.0.0.1:8000")
        self.addCleanup(self.client.close)
        self.pdf = pdf_bytes([
            "Payment: Invoices are due within 30 days.",
            None,
            "Termination: Either party may terminate with 60 days of written notice.",
        ])

    def ollama_response(self, request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})
        self.assertEqual(request.url.path, "/api/chat")
        self.assertEqual(request.method, "POST")
        self.chat_requests.append(json.loads(request.content))
        answer = self.retry_answer if self.retry_answer is not None and len(self.chat_requests) == 2 else self.answer
        return httpx.Response(200, json={
            "message": {"role": "assistant", "content": answer},
            "done": True, "done_reason": "stop",
        })

    def upload(self, data=None, filename="contract.pdf"):
        return self.client.post("/api/documents", files={
            "file": (filename, self.pdf if data is None else data, "application/pdf"),
        })

    def test_complete_pipeline_returns_cited_answer_and_correct_physical_page(self):
        uploaded = self.upload()
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        document = uploaded.json()["document"]
        self.assertEqual(document["pages"], 3)
        self.assertEqual(document["skipped_pages"], [2])
        self.assertTrue(uploaded.json()["warnings"])
        self.assertEqual(len(self.embedder.calls), 1)
        self.assertEqual(len(self.embedder.calls[0]), 2)

        response = self.client.post("/api/ask", json={"question": "When are invoices due?"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertFalse(body["refused"])
        self.assertEqual(body["answer"], self.answer)
        self.assertEqual(len(self.chat_requests), 1)
        self.assertEqual(body["mode"], "local")
        source = body["sources"][0]
        self.assertEqual(source["document_id"], document["id"])
        self.assertEqual(source["page"], 1)
        self.assertEqual(source["citation"], "S1")
        self.assertEqual(source["filename"], "contract.pdf")
        self.assertIn("Invoices are due within 30 days.", source["text"])
        self.assertTrue(body["warnings"])
        self.assertEqual(self.embedder.calls[-1], ["When are invoices due?"])

        payload = self.chat_requests[0]
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["model"], "llama3.2:3b")
        self.assertEqual([m["role"] for m in payload["messages"]], ["system", "user"])
        user_content = payload["messages"][1]["content"].removeprefix("PDF excerpts:\n")
        evidence, evidence_end = json.JSONDecoder().raw_decode(user_content)
        self.assertEqual(evidence[0]["pdf_page"], 1)
        self.assertEqual(evidence[0]["excerpt"], source["text"])
        self.assertIn("Question: When are invoices due?", user_content[evidence_end:])
        self.assertEqual(payload["options"]["temperature"], 0)
        health = self.client.get("/api/health").json()
        self.assertTrue(health["llm"]["reachable"])
        self.assertTrue(health["llm"]["available"])
        self.assertTrue(health["embedding"]["loaded"])
        self.assertEqual(health["storage"], {"documents": 1, "chunks": 2})

    def test_demo_never_touches_embedding_or_llm_boundaries(self):
        settings = Settings(data_dir=Path(self.temp.name), demo=True)
        service = RAGService(settings, embedder=ForbiddenModel(), llm=ForbiddenModel())
        with TestClient(create_app(settings, service=service)) as client:
            upload = client.post("/api/documents", files={"file": ("demo.pdf", self.pdf, "application/pdf")})
            self.assertEqual(upload.status_code, 200, upload.text)
            result = client.post("/api/ask", json={"question": "When are invoices due?"})
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()["mode"], "demo")
            self.assertIn("not an LLM-generated answer", result.json()["answer"])
            self.assertTrue(result.json()["sources"])
            health = client.get("/api/health").json()
            self.assertEqual(health["embedding"]["mode"], "demo")
            self.assertFalse(health["llm"]["available"])
        self.assertEqual(self.embedder.calls, [])
        self.assertEqual(self.chat_requests, [])

    def test_absent_evidence_returns_refusal_without_calling_llm(self):
        self.upload()
        response = self.client.post("/api/ask", json={"question": "What is the annual warranty cap?"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["refused"])
        self.assertEqual(response.json()["sources"], [])
        self.assertEqual(response.json()["answer"], NO_EVIDENCE)
        self.assertEqual(self.chat_requests, [])

    def test_not_found_gets_one_evidence_first_retry_with_the_same_passages(self):
        self.upload(pdf_bytes(["Confidentiality: The supplier must protect shared information. "
                               "This duty continues for three years after the agreement ends."]))
        self.answer = "NOT_FOUND"
        self.retry_answer = "The confidentiality duty continues for three years. [S1]"
        response = self.client.post("/api/ask", json={
            "question": "How long does confidentiality continue after the agreement ends?",
        })
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertFalse(body["refused"])
        self.assertEqual(body["answer"], self.retry_answer)
        first, retry = [request["messages"] for request in self.chat_requests]
        self.assertIn("Read adjacent sentences to resolve references", first[0]["content"])
        self.assertIn("First identify the exact supporting wording", retry[0]["content"])
        self.assertEqual(first[1], retry[1])

    def test_not_found_and_missing_or_unknown_references_show_a_direct_quote(self):
        self.upload()
        for model_answer, retry_answer, expected_calls in [
            ("NOT_FOUND", "NOT_FOUND", 2),
            ("NOT_FOUND", "The fee is one million. [S99]", 2),
            ("The fee is one million.", None, 1),
            ("The fee is one million. [S1] [S99]", None, 1),
        ]:
            with self.subTest(model_answer=model_answer, retry_answer=retry_answer):
                self.chat_requests.clear()
                self.answer = model_answer
                self.retry_answer = retry_answer
                response = self.client.post("/api/ask", json={"question": "When are invoices due?"})
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertTrue(body["refused"])
                self.assertEqual(body["answer_type"], "source_quote")
                self.assertEqual(body["answer"], "[S1] contract.pdf · PDF page 1\n\n" + body["sources"][0]["text"])
                self.assertEqual(len(self.chat_requests), expected_calls)

    def test_duplicate_upload_and_server_restart_reuse_persisted_chunks(self):
        first = self.upload().json()
        again = self.upload(filename="renamed.pdf").json()
        self.assertFalse(first["duplicate"])
        self.assertTrue(again["duplicate"])
        self.assertEqual(first["document"], again["document"])
        self.assertEqual(len(self.embedder.calls), 1)
        restarted_embedder = DeterministicEmbedder()
        restarted = RAGService(self.settings, embedder=restarted_embedder, llm=self.llm)
        with TestClient(create_app(self.settings, service=restarted)) as client:
            self.assertEqual(len(client.get("/api/documents").json()["documents"]), 1)
            result = client.post("/api/search", json={"question": "When are invoices due?"})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["sources"][0]["document_id"], first["document"]["id"])
        self.assertEqual(restarted_embedder.calls, [["When are invoices due?"]])

    def test_document_filters_are_enforced_and_invalid_selections_explained(self):
        first = self.upload().json()["document"]["id"]
        second = self.upload(pdf_bytes(["Payment: Invoices are due within 90 days."]), "other.pdf").json()["document"]["id"]
        response = self.client.post("/api/search", json={
            "question": "When are invoices due?", "document_ids": [second], "top_k": 1,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual([source["document_id"] for source in response.json()["sources"]], [second])
        self.assertIn("90 days", response.json()["sources"][0]["text"])
        self.assertNotEqual(first, second)
        for ids, expected in [([], 400), (["f" * 64], 404)]:
            with self.subTest(ids=ids):
                response = self.client.post("/api/search", json={
                    "question": "When are invoices due?", "document_ids": ids,
                })
                self.assertEqual(response.status_code, expected)
                self.assertIn("detail", response.json())
        self.assertEqual(self.chat_requests, [])

    def test_pdf_download_delete_and_missing_document_responses(self):
        document_id = self.upload().json()["document"]["id"]
        download = self.client.get(f"/api/documents/{document_id}/file")
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.content, self.pdf)
        self.assertEqual(download.headers["content-type"], "application/pdf")
        self.assertEqual(download.headers["content-security-policy"], "sandbox")
        self.assertEqual(self.client.delete(f"/api/documents/{document_id}").status_code, 200)
        self.assertEqual(self.client.get("/api/documents").json()["documents"], [])
        self.assertEqual(self.service.store.chunk_rows(), [])
        self.assertEqual(self.client.get(f"/api/documents/{document_id}/file").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/documents/{document_id}").status_code, 404)
        empty = self.client.post("/api/ask", json={"question": "When are invoices due?"})
        self.assertEqual(empty.status_code, 400)
        self.assertIn("Upload a PDF", empty.json()["detail"])

    def test_invalid_pdf_schema_and_file_body_limits(self):
        for data, filename, expected in [
            (b"not a pdf", "file.pdf", 400),
            (self.pdf, "file.txt", 400),
            (pdf_bytes([None]), "scan.pdf", 400),
            (b"x" * (1024 * 1024 + 1), "huge.pdf", 413),
        ]:
            with self.subTest(filename=filename, expected=expected):
                self.assertEqual(self.upload(data, filename).status_code, expected)
        for body in [
            {}, {"question": "x"}, {"question": "x" * 1001},
            {"question": "valid question", "document_ids": ["bad-id"]},
            {"question": "valid question", "top_k": 9},
            {"question": "valid question", "unknown_field": True},
        ]:
            with self.subTest(body=body):
                response = self.client.post("/api/search", json=body)
                self.assertEqual(response.status_code, 422)
                self.assertIsInstance(response.json()["detail"], str)
        too_large = self.client.post("/api/search", content=b"{}", headers={
            "content-type": "application/json", "content-length": str(3 * 1024 * 1024),
        })
        self.assertEqual(too_large.status_code, 413)
        malformed_length = self.client.post("/api/search", content=b"{}", headers={"content-length": "invalid"})
        self.assertEqual(malformed_length.status_code, 400)
        self.assertEqual(self.service.store.documents(), [])
        self.assertEqual(self.embedder.calls, [])

    def test_browser_origin_fetch_site_and_host_guards(self):
        self.upload()
        body = {"question": "When are invoices due?"}
        for headers in [
            {"origin": "https://unrelated.example"},
            {"origin": "null"},
            {"origin": "http://127.0.0.1:9999"},
            {"sec-fetch-site": "cross-site"},
        ]:
            with self.subTest(headers=headers):
                self.assertEqual(self.client.post("/api/search", json=body, headers=headers).status_code, 403)
        same_origin = self.client.post("/api/search", json=body, headers={
            "origin": "http://127.0.0.1:8000", "sec-fetch-site": "same-origin",
        })
        self.assertEqual(same_origin.status_code, 200)
        self.assertEqual(self.client.get("/api/documents", headers={"host": "unrelated.example"}).status_code, 400)
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("script-src 'self'", page.headers["content-security-policy"])
        self.assertEqual(page.headers["x-content-type-options"], "nosniff")


class TestOllamaHTTPBoundary(unittest.TestCase):
    sources = [{"citation": "S1", "filename": "contract.pdf", "page": 2,
                "text": "Payment is due in 30 days."}]

    @staticmethod
    def client(handler, model="llama3.2:3b"):
        return OllamaClient("http://127.0.0.1:11434", model, transport=httpx.MockTransport(handler))

    def test_tags_models_missing_aliases_and_malformed_responses(self):
        scenarios = [
            ({"models": [{"name": "llama3.2:3b"}]}, "llama3.2:3b", True, True),
            ({"models": [{"model": "llama3.2:latest"}]}, "llama3.2", True, True),
            ({"models": []}, "llama3.2:3b", True, False),
            ({"wrong-key": []}, "llama3.2:3b", False, False),
            ([], "llama3.2:3b", False, False),
        ]
        for body, model, reachable, available in scenarios:
            with self.subTest(body=body, model=model):
                def handler(request):
                    self.assertEqual(request.method, "GET")
                    self.assertEqual(request.url.path, "/api/tags")
                    return httpx.Response(200, json=body)
                result = self.client(handler, model).status()
                self.assertEqual(result["reachable"], reachable)
                self.assertEqual(result["available"], available)
                if not available:
                    self.assertIsInstance(result["error"], str)

    def test_generation_http_errors_empty_malformed_and_truncated_responses(self):
        scenarios = [
            (404, {"error": "model missing"}, 503),
            (500, {"error": "server error"}, 502),
            (200, {"error": "model error"}, 503),
            (200, {"message": {"content": ""}}, 502),
            (200, [], 502),
            (200, {"message": {"content": "partial [S1]"}, "done_reason": "length"}, 502),
        ]
        for http_status, body, expected in scenarios:
            with self.subTest(http_status=http_status, body=body):
                handler = lambda request: httpx.Response(http_status, json=body)
                with self.assertRaises(AppError) as raised:
                    self.client(handler).generate("When is payment due?", self.sources)
                self.assertEqual(raised.exception.status_code, expected)
        with self.assertRaises(AppError) as malformed:
            self.client(lambda request: httpx.Response(200, content=b"not JSON")).generate("Question?", self.sources)
        self.assertEqual(malformed.exception.status_code, 502)

    def test_connection_and_timeout_errors_are_actionable_without_retrying(self):
        for exception_type, expected in [(httpx.ConnectError, 503), (httpx.ReadTimeout, 504)]:
            with self.subTest(exception_type=exception_type):
                calls = []
                def handler(request):
                    calls.append(request)
                    raise exception_type("test failure", request=request)
                client = self.client(handler)
                with self.assertRaises(AppError) as raised:
                    client.generate("When is payment due?", self.sources)
                self.assertEqual(raised.exception.status_code, expected)
                self.assertIn("Search passages works without Ollama", str(raised.exception))
                self.assertEqual(len(calls), 1)
                self.assertFalse(client.status()["reachable"])

    def test_prompt_budget_preserves_whole_passages_and_consistent_source_ids(self):
        sources = [dict(self.sources[0], citation=f"S{i + 1}", text=("Clause " + str(i) + " ") * 140)
                   for i in range(8)]
        fitted = fit_sources("What are the terms?", sources, max_prompt_bytes=3000)
        self.assertGreater(len(fitted), 0)
        self.assertLess(len(fitted), len(sources))
        self.assertEqual([source["citation"] for source in fitted], [f"S{i + 1}" for i in range(len(fitted))])
        self.assertTrue(all(source["text"] in [item["text"] for item in sources] for source in fitted))
        byte_length = sum(len(message["content"].encode("utf-8"))
                          for message in make_messages("What are the terms?", fitted, retry=True))
        self.assertLessEqual(byte_length, 3000)
        self.assertEqual(fit_sources("Question?", sources, max_prompt_bytes=5), [])


if __name__ == "__main__":
    unittest.main()
