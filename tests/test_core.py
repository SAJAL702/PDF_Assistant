"""Offline regression tests for PDF ingestion, chunking, and local retrieval.

Run from the project directory: python -m unittest discover -s tests -v
The fixtures are built in memory; no model, model download, or Ollama is used.
"""

from io import BytesIO
from pathlib import Path
import sqlite3
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject, NumberObject

from app.config import Settings
from app.embeddings import MiniLMEmbedder
from app.errors import AppError
from app.ingest import Chunk, DemoTokenizer, PageText, create_chunks, extract_pages, safe_filename
from app.store import DocumentStore, normalize_vectors


def pdf_bytes(pages: list[str | None], password: str | None = None) -> bytes:
    """Make selectable-text/blank PDF fixtures without a PDF-generation package."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text is None:
            continue
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
        })
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    if password is not None:
        writer.encrypt(password, algorithm="RC4-128")
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def image_only_pdf_bytes() -> bytes:
    """A real image XObject with no selectable-text layer, like a scan."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    image = DecodedStreamObject()
    image.update({
        NameObject("/Type"): NameObject("/XObject"),
        NameObject("/Subtype"): NameObject("/Image"),
        NameObject("/Width"): NumberObject(1),
        NameObject("/Height"): NumberObject(1),
        NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
        NameObject("/BitsPerComponent"): NumberObject(8),
    })
    image.set_data(b"\x20\x40\x80")
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/XObject"): DictionaryObject({NameObject("/Im0"): writer._add_object(image)}),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"q 100 0 0 100 72 600 cm /Im0 Do Q")
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


class TokenizerWithSpecialTokens(DemoTokenizer):
    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 2


class TestPDFExtraction(unittest.TestCase):
    def test_text_is_extracted_with_physical_page_numbers_and_blank_warning(self):
        data = pdf_bytes(["Payment is due in 30 days.", None, "Either Party May Terminate."])
        pages, count, skipped = extract_pages(data)
        self.assertEqual(count, 3)
        self.assertEqual(skipped, [2])
        self.assertEqual([page.page for page in pages], [1, 3])
        self.assertIn("Payment is due in 30 days.", pages[0].text)
        self.assertIn("Either Party May Terminate.", pages[1].text)

    def test_blank_page_result_requires_ocr(self):
        with self.assertRaisesRegex(AppError, "Scanned/image-only PDFs need OCR"):
            extract_pages(pdf_bytes([None]))

    def test_image_only_scanned_page_requires_ocr(self):
        with self.assertRaisesRegex(AppError, "Scanned/image-only PDFs need OCR"):
            extract_pages(image_only_pdf_bytes())

    def test_password_protected_pdf_has_actionable_error(self):
        with self.assertRaisesRegex(AppError, "password protected"):
            extract_pages(pdf_bytes(["Private content"], password="test-secret"))

    def test_encrypted_pdf_with_empty_user_password_can_be_read(self):
        pages, _, _ = extract_pages(pdf_bytes(["Readable protected content"], password=""))
        self.assertIn("Readable protected content", pages[0].text)

    def test_page_cap_is_checked_before_extraction(self):
        with self.assertRaises(AppError) as raised:
            extract_pages(pdf_bytes(["One", "Two"]), max_pages=1)
        self.assertEqual(raised.exception.status_code, 413)
        self.assertIn("2 pages", str(raised.exception))

    def test_invalid_empty_and_pageless_files_are_rejected(self):
        for data in (b"", b"plain text", b"%PDF-malformed", pdf_bytes([])):
            with self.subTest(data=data[:30]), self.assertRaises(AppError):
                extract_pages(data)

    def test_uploaded_filename_discards_paths_and_controls(self):
        self.assertEqual(safe_filename("C:\\contracts\\Client\x00.pdf"), "Client.pdf")
        self.assertEqual(safe_filename("../../../../sample.pdf"), "sample.pdf")
        self.assertEqual(safe_filename("\x00\n"), "document.pdf")
        self.assertLessEqual(len(safe_filename("A" * 300)), 180)


class TestChunking(unittest.TestCase):
    def test_overlap_token_budget_and_full_tail_coverage(self):
        words = [f"Token{i}" for i in range(13)]
        chunks = create_chunks([PageText(7, " ".join(words))], "doc", DemoTokenizer(),
                               chunk_tokens=5, overlap=2)
        self.assertEqual([chunk.text.split() for chunk in chunks],
                         [words[0:5], words[3:8], words[6:11], words[9:13]])
        self.assertEqual([chunk.token_count for chunk in chunks], [5, 5, 5, 4])
        self.assertEqual([chunk.chunk_id for chunk in chunks],
                         ["doc:7:0", "doc:7:1", "doc:7:2", "doc:7:3"])
        self.assertTrue(all(chunk.page == 7 for chunk in chunks))

    def test_original_case_spacing_and_punctuation_are_preserved(self):
        text = "The CLIENT shall\nPAY  INR 5,000.00; within 30 days!"
        chunks = create_chunks([PageText(1, text)], "doc", DemoTokenizer(),
                               chunk_tokens=4, overlap=1)
        self.assertEqual(chunks[0].text, "The CLIENT shall\nPAY")
        self.assertTrue(all(chunk.text in text for chunk in chunks))
        self.assertIn("INR 5,000.00;", " ".join(chunk.text for chunk in chunks))

    def test_page_boundaries_and_chunk_ids_are_not_merged(self):
        chunks = create_chunks([PageText(1, "Page One"), PageText(3, "Page Three")],
                               "doc", DemoTokenizer(), chunk_tokens=5, overlap=0)
        self.assertEqual([(chunk.page, chunk.chunk_id) for chunk in chunks],
                         [(1, "doc:1:0"), (3, "doc:3:0")])

    def test_special_tokens_are_included_in_model_limit_validation(self):
        tokenizer = TokenizerWithSpecialTokens()
        with self.assertRaisesRegex(AppError, "token limit"):
            create_chunks([PageText(1, "A B C")], "doc", tokenizer,
                          chunk_tokens=255, overlap=0, max_sequence_length=256)
        chunks = create_chunks([PageText(1, "A B C")], "doc", tokenizer,
                               chunk_tokens=254, overlap=0, max_sequence_length=256)
        self.assertEqual(len(chunks), 1)

    def test_invalid_chunk_settings_and_empty_text_are_rejected(self):
        for chunk_tokens, overlap in [(0, 0), (-1, 0), (4, -1), (4, 4), (4, 5)]:
            with self.subTest(chunk_tokens=chunk_tokens, overlap=overlap), self.assertRaises(AppError):
                create_chunks([PageText(1, "text")], "doc", DemoTokenizer(), chunk_tokens, overlap)
        with self.assertRaisesRegex(AppError, "No usable text chunks"):
            create_chunks([PageText(1, "  ")], "doc", DemoTokenizer())

    def test_character_guard_still_makes_progress_and_preserves_tail(self):
        words = [letter * 800 for letter in "ABCDE"]
        chunks = create_chunks([PageText(1, " ".join(words))], "doc", DemoTokenizer(),
                               chunk_tokens=5, overlap=1)
        self.assertTrue(all(len(chunk.text) <= 1800 for chunk in chunks))
        self.assertTrue(chunks[-1].text.endswith(words[-1]))
        self.assertEqual(set(" ".join(chunk.text for chunk in chunks).split()), set(words))
        with self.assertRaisesRegex(AppError, "unusually long unbroken text"):
            create_chunks([PageText(1, "X" * 1801)], "doc", DemoTokenizer())


class TestEmbeddingBoundary(unittest.TestCase):
    def test_model_loading_is_lazy_and_config_is_passed_without_network(self):
        calls = []
        fake = types.SimpleNamespace(tokenizer=DemoTokenizer(), max_seq_length=256)

        def factory(*args, **kwargs):
            calls.append((args, kwargs))
            return fake

        embedder = MiniLMEmbedder("test-model", offline=True)
        self.assertFalse(embedder.loaded)
        with patch.dict("sys.modules", {"sentence_transformers": types.SimpleNamespace(SentenceTransformer=factory)}):
            self.assertIs(embedder.tokenizer, fake.tokenizer)
            self.assertEqual(embedder.max_sequence_length, 256)
        self.assertTrue(embedder.loaded)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], (("test-model",), {
            "device": "cpu", "trust_remote_code": False, "local_files_only": True,
        }))

    def test_overlong_input_is_rejected_before_model_encoding(self):
        def forbidden_encode(*args, **kwargs):
            self.fail("The transformer must not run on an overlong input.")

        embedder = MiniLMEmbedder("test-model")
        embedder._model = types.SimpleNamespace(
            tokenizer=DemoTokenizer(), max_seq_length=4, encode=forbidden_encode,
        )
        with self.assertRaisesRegex(AppError, "token limit"):
            embedder.encode(["one two three four five"])

    def test_normalized_numpy_encoding_is_requested(self):
        calls = []

        def fake_encode(texts, **kwargs):
            calls.append((texts, kwargs))
            return [[0.6, 0.8]]

        embedder = MiniLMEmbedder("test-model")
        embedder._model = types.SimpleNamespace(
            tokenizer=DemoTokenizer(), max_seq_length=256, encode=fake_encode,
        )
        vectors = embedder.encode(["test text"])
        self.assertEqual(vectors.dtype, np.float32)
        self.assertEqual(vectors.shape, (1, 2))
        self.assertTrue(calls[0][1]["normalize_embeddings"])
        self.assertTrue(calls[0][1]["convert_to_numpy"])


class TestVectorStore(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "index.sqlite3"
        self.store = DocumentStore(self.path, "test-signature")

    def add_document(self, document_id="a", vectors=None, count=1):
        if vectors is None:
            vectors = np.tile([3.0, 4.0], (count, 1))
        chunks = [Chunk(f"{document_id}:1:{i}", 1, f"Source {document_id} clause {i}", 4)
                  for i in range(count)]
        return self.store.add(document_id, f"{document_id}.pdf", b"test-pdf", 2, [2], chunks, vectors)

    def test_vectors_are_normalized_and_invalid_values_are_rejected(self):
        np.testing.assert_allclose(normalize_vectors([[3, 4], [10, 0]]), [[0.6, 0.8], [1, 0]])
        for vectors in ([1, 2], [[0, 0]], [[np.nan, 1]], [[np.inf, 1]], np.empty((1, 0))):
            with self.subTest(vectors=vectors), self.assertRaises(AppError):
                normalize_vectors(vectors)

    def test_cosine_ranking_ignores_magnitude_and_supports_filters_and_threshold(self):
        self.add_document("a", [[100, 0]])
        self.add_document("b", [[2, 2]])
        self.add_document("c", [[0, 8]])
        self.add_document("d", [[-3, 0]])
        results = self.store.semantic_search(np.array([7, 0]), None, 3, 0.0)
        self.assertEqual([item["document_id"] for item in results], ["a", "b", "c"])
        self.assertAlmostEqual(results[0]["score"], 1.0)
        self.assertAlmostEqual(results[1]["score"], 2 ** -0.5, places=6)
        self.assertEqual(len(self.store.semantic_search(np.array([1, 0]), None, 5, 0.8)), 1)
        self.assertEqual(self.store.semantic_search(np.array([1, 0]), [], 3, 0), [])
        filtered = self.store.semantic_search(np.array([1, 0]), ["b"], 3, 0)
        self.assertEqual([item["document_id"] for item in filtered], ["b"])
        self.assertNotIn("embedding", filtered[0])

    def test_duplicate_document_is_idempotent_and_survives_reopening(self):
        original, duplicate = self.add_document()
        self.assertFalse(duplicate)
        again, duplicate = self.add_document()
        self.assertTrue(duplicate)
        self.assertEqual(original, again)
        reopened = DocumentStore(self.path, "test-signature")
        self.assertEqual(len(reopened.documents()), 1)
        self.assertEqual(len(reopened.chunk_rows()), 1)
        self.assertEqual(reopened.get_document("a")["skipped_pages"], [2])
        self.assertEqual(reopened.get_pdf("a"), ("a.pdf", b"test-pdf"))
        result = reopened.semantic_search(np.array([3, 4]), None, 1, 0.99)
        self.assertEqual(result[0]["document_id"], "a")

    def test_invalid_vectors_and_count_do_not_write_partial_documents(self):
        self.add_document("existing")
        before = self.store.documents()
        for vectors in ([[0, 0]], [[np.nan, 1]], [[1, 0], [0, 1]]):
            with self.subTest(vectors=vectors), self.assertRaises(AppError):
                self.add_document("invalid", vectors)
        self.assertEqual(self.store.documents(), before)
        self.assertEqual(len(self.store.chunk_rows()), 1)

    def test_database_failure_rolls_back_document_and_dimension_metadata(self):
        chunks = [Chunk("same-id", 1, "One", 1), Chunk("same-id", 1, "Two", 1)]
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.add("broken", "bad.pdf", b"pdf", 1, [], chunks, np.array([[1, 0], [0, 1]]))
        self.assertEqual(self.store.documents(), [])
        self.assertEqual(self.store.chunk_rows(), [])
        # A failed two-dimensional write must not prevent a valid new dimension.
        self.add_document("valid", [[1, 2, 3]])
        self.assertEqual(len(self.store.documents()), 1)

    def test_signature_mismatch_and_embedding_dimension_changes_are_rejected(self):
        self.add_document("a")
        with self.assertRaises(AppError) as signature_error:
            DocumentStore(self.path, "different-model-or-chunks")
        self.assertEqual(signature_error.exception.status_code, 409)
        with self.assertRaises(AppError) as dimension_error:
            self.add_document("b", [[1, 2, 3]])
        self.assertEqual(dimension_error.exception.status_code, 409)
        self.assertEqual([item["id"] for item in self.store.documents()], ["a"])
        with self.assertRaises(AppError) as query_error:
            self.store.semantic_search(np.array([1, 2, 3]), None, 3, 0)
        self.assertEqual(query_error.exception.status_code, 409)

    def test_delete_cascades_and_allows_new_dimension_after_last_document(self):
        self.add_document("a", count=2)
        self.store.delete("a")
        self.assertEqual(self.store.documents(), [])
        self.assertEqual(self.store.chunk_rows(), [])
        self.assertIsNone(self.store.get_document("a"))
        with self.assertRaises(AppError) as missing_pdf:
            self.store.get_pdf("a")
        self.assertEqual(missing_pdf.exception.status_code, 404)
        with self.assertRaises(AppError) as missing_delete:
            self.store.delete("a")
        self.assertEqual(missing_delete.exception.status_code, 404)
        self.add_document("new", [[1, 2, 3]])
        self.assertEqual(len(self.store.chunk_rows()), 1)

    def test_demo_null_vectors_cannot_be_used_for_semantic_search(self):
        chunk = Chunk("demo:1:0", 1, "Demo text", 2)
        self.store.add("demo", "demo.pdf", b"pdf", 1, [], [chunk], None)
        with self.assertRaises(AppError) as raised:
            self.store.semantic_search(np.array([1, 0]), None, 3, 0)
        self.assertEqual(raised.exception.status_code, 409)


class TestConfiguration(unittest.TestCase):
    def test_demo_and_real_indexes_and_signatures_are_separate(self):
        normal = Settings()
        demo = Settings(demo=True)
        self.assertNotEqual(normal.database_path, demo.database_path)
        self.assertNotEqual(normal.index_signature, demo.index_signature)
        self.assertNotEqual(normal.index_signature, Settings(chunk_tokens=180).index_signature)

    def test_invalid_limits_and_nonlocal_endpoints_are_rejected(self):
        invalid = [
            {"chunk_overlap": 200}, {"chunk_tokens": 256}, {"top_k": 0},
            {"min_similarity": 1.1}, {"max_pages": 0}, {"max_upload_mb": 101},
            {"chat_model": "model-cloud"}, {"embedding_model": "  "},
        ]
        for fields in invalid:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                Settings(**fields)
        for url in ["https://example.com", "http://example.com", "http://localhost/path",
                    "http://user:pass@localhost", "http://localhost?key=value"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                Settings(ollama_url=url)


if __name__ == "__main__":
    unittest.main()
