"""The RAG pipeline, kept independent of the web interface for learning/tests."""

from collections import Counter
import hashlib
import math
import re
import threading

from .config import Settings
from .embeddings import MiniLMEmbedder
from .errors import AppError
from .ingest import DemoTokenizer, create_chunks, extract_pages, safe_filename
from .llm import NO_EVIDENCE, OllamaClient, fit_sources, validate_citations
from .store import DocumentStore

STOP_WORDS = set("a an and are as at be by can do does for from how i in is it its me must of on or our please should that the their them there these they this to under us was we what when where which who will with would you your about agreement contract document documents much needed".split())
ALIASES = {"terminate": "termination", "terminated": "termination", "terminating": "termination",
           "invoices": "invoice", "paid": "payment", "pay": "payment", "payments": "payment",
           "days": "day", "warranties": "warranty"}


def terms(text: str) -> list[str]:
    words = re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)
    return [ALIASES.get(word, word) for word in words if word not in STOP_WORDS and len(word) > 1]


def keyword_search(question: str, rows: list[dict], top_k: int) -> list[dict]:
    """BM25-style word matching only; this is NOT the semantic RAG backend."""
    query = set(terms(question))
    if not query or not rows:
        return []
    counts = [Counter(terms(row["text"])) for row in rows]
    average_length = sum(sum(c.values()) for c in counts) / len(counts) or 1
    idf = {word: math.log(1 + (len(counts) - sum(word in c for c in counts) + 0.5)
                         / (sum(word in c for c in counts) + 0.5)) for word in query}
    matches = []
    for row, count in zip(rows, counts):
        score = 0.0
        for word in query:
            frequency = count[word]
            if frequency:
                score += idf[word] * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * sum(count.values()) / average_length))
        if score > 0:
            item = {key: value for key, value in row.items() if key != "embedding"}
            item["score"] = round(score / (1 + score), 6)
            matches.append(item)
    return sorted(matches, key=lambda item: -item["score"])[:top_k]


class RAGService:
    def __init__(self, settings: Settings, *, embedder=None, llm=None):
        self.settings = settings
        self.store = DocumentStore(settings.database_path, settings.index_signature)
        self.embedder = embedder or MiniLMEmbedder(settings.embedding_model, offline=settings.offline)
        self.llm = llm or OllamaClient(settings.ollama_url, settings.chat_model)
        self._ingest_lock = threading.Lock()

    @property
    def mode(self) -> str:
        return "demo" if self.settings.demo else "local"

    def ingest(self, filename: str, data: bytes) -> dict:
        if len(data) > self.settings.max_upload_mb * 1024 * 1024:
            raise AppError(f"The upload limit is {self.settings.max_upload_mb} MB.", 413)
        name = safe_filename(filename)
        if not name.lower().endswith(".pdf"):
            raise AppError("Choose a file with a .pdf extension.")
        document_id = hashlib.sha256(data).hexdigest()
        with self._ingest_lock:
            existing = self.store.get_document(document_id)
            if existing:
                return {"document": existing, "duplicate": True, "warnings": self._page_warnings(existing["skipped_pages"])}
            pages, page_count, skipped = extract_pages(data, max_pages=self.settings.max_pages)
            if self.settings.demo:
                tokenizer, max_sequence = DemoTokenizer(), 256
            else:
                tokenizer, max_sequence = self.embedder.tokenizer, self.embedder.max_sequence_length
            chunks = create_chunks(pages, document_id, tokenizer, self.settings.chunk_tokens,
                                   self.settings.chunk_overlap, max_sequence)
            vectors = None if self.settings.demo else self.embedder.encode([c.text for c in chunks])
            document, duplicate = self.store.add(document_id, name, data, page_count, skipped, chunks, vectors)
            return {"document": document, "duplicate": duplicate, "warnings": self._page_warnings(skipped)}

    @staticmethod
    def _page_warnings(skipped: list[int]) -> list[str]:
        if not skipped:
            return []
        displayed = ", ".join(map(str, skipped[:20])) + (" …" if len(skipped) > 20 else "")
        return [f"No text was found on PDF page(s) {displayed}; those pages were not indexed. Scanned pages need OCR."]

    def _validate_request(self, question: str, document_ids: list[str] | None, top_k: int | None) -> tuple[str, int]:
        question = question.strip()
        if not 3 <= len(question) <= 1000:
            raise AppError("Ask a complete question between 3 and 1,000 characters.")
        if document_ids == []:
            raise AppError("Select at least one document to search.")
        documents = self.store.documents()
        if not documents:
            raise AppError("Upload a PDF or load the sample before asking a question.")
        known = {document["id"] for document in documents}
        if document_ids is not None and not set(document_ids).issubset(known):
            raise AppError("A selected document was removed. Refresh the document list and try again.", 404)
        count = self.settings.top_k if top_k is None else top_k
        if not 1 <= count <= 8:
            raise AppError("Choose between 1 and 8 source passages.")
        return question, count

    def search(self, question: str, document_ids: list[str] | None = None, top_k: int | None = None) -> dict:
        question, count = self._validate_request(question, document_ids, top_k)
        if self.settings.demo:
            sources = keyword_search(question, self.store.chunk_rows(document_ids), count)
        else:
            vector = self.embedder.encode([question])[0]
            sources = self.store.semantic_search(vector, document_ids, count, self.settings.min_similarity)
        sources = [dict(source, citation=f"S{i + 1}") for i, source in enumerate(sources)]
        warnings = []
        selected = set(document_ids) if document_ids is not None else None
        for document in self.store.documents():
            if (selected is None or document["id"] in selected) and document["skipped_pages"]:
                warnings.append(f"{document['filename']}: " + self._page_warnings(document["skipped_pages"])[0])
        return {"sources": sources, "warnings": warnings, "mode": self.mode}

    def ask(self, question: str, document_ids: list[str] | None = None, top_k: int | None = None) -> dict:
        result = self.search(question, document_ids, top_k)
        question = question.strip()
        sources = result["sources"]
        if not sources:
            return dict(result, answer=NO_EVIDENCE, refused=True)
        if self.settings.demo:
            answer = "Demo: these are matching excerpts, not an LLM-generated answer.\n\n" + "\n\n".join(
                f"[{s['citation']}] {s['text']}" for s in sources[:3])
            return dict(result, answer=answer, refused=False)
        fitted = fit_sources(question, sources)
        if not fitted:
            result["warnings"].append("The retrieved passages exceeded the model's answer context limit.")
            return self._quote_top_source(result)
        if len(fitted) < len(sources):
            result["warnings"].append("Some retrieved passages did not fit the answer context; the sources shown are the ones sent to the model.")
        result["sources"] = fitted
        answer = self.llm.generate(question, fitted)
        if answer.strip() == "NOT_FOUND":
            answer = self.llm.generate(question, fitted, retry=True)
        if answer.strip() == "NOT_FOUND":
            result["warnings"].append("The model did not find a supported answer after two attempts.")
            return self._quote_top_source(result)
        if not validate_citations(answer, fitted):
            result["warnings"].append("The model's answer was withheld because its source references were missing or invalid.")
            return self._quote_top_source(result)
        return dict(result, answer=answer, refused=False)

    @staticmethod
    def _quote_top_source(result: dict) -> dict:
        source = result["sources"][0]
        quote = f"[{source['citation']}] {source['filename']} · PDF page {source['page']}\n\n{source['text']}"
        return dict(result, answer=quote, refused=True, answer_type="source_quote")

    def health(self) -> dict:
        documents = self.store.documents()
        llm = ({"reachable": False, "model": self.settings.chat_model, "available": False,
                "models": [], "error": "Demo mode does not call Ollama."}
               if self.settings.demo else self.llm.status())
        return {"status": "ok", "mode": self.mode, "llm": llm,
                "embedding": {"model": self.settings.embedding_model,
                              "loaded": self.embedder.loaded if not self.settings.demo else False,
                              "mode": "demo" if self.settings.demo else "semantic"},
                "storage": {"documents": len(documents), "chunks": sum(d["chunks"] for d in documents)},
                "limits": {"max_upload_mb": self.settings.max_upload_mb, "max_question_chars": 1000}}
