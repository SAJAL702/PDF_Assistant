"""Transactional local storage plus exact cosine search for small collections."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import numpy as np

from .errors import AppError
from .ingest import Chunk


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise AppError("The embedding model returned invalid vectors.", 503)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise AppError("The embedding model returned empty vectors.", 503)
    return np.asarray(vectors / norms, dtype="<f4")


class DocumentStore:
    def __init__(self, path: Path, signature: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, filename TEXT NOT NULL, pages INTEGER NOT NULL,
                    chunks INTEGER NOT NULL, created_at TEXT NOT NULL, skipped_pages TEXT NOT NULL,
                    pdf BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    page INTEGER NOT NULL, text TEXT NOT NULL, token_count INTEGER NOT NULL, embedding BLOB
                );
                CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
            """)
            saved = db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
            if saved and saved[0] != signature:
                raise AppError("The saved index uses different embedding/chunk settings. Restore your old config.toml, or choose a new storage directory and upload your PDFs again.", 409)
            db.execute("INSERT OR IGNORE INTO metadata(key,value) VALUES ('signature',?)", (signature,))

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _document(row) -> dict:
        result = dict(row)
        result.pop("pdf", None)
        result["skipped_pages"] = json.loads(result["skipped_pages"])
        return result

    def documents(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT id,filename,pages,chunks,created_at,skipped_pages FROM documents ORDER BY created_at DESC,id").fetchall()
        return [self._document(row) for row in rows]

    def get_document(self, document_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT id,filename,pages,chunks,created_at,skipped_pages FROM documents WHERE id=?", (document_id,)).fetchone()
        return self._document(row) if row else None

    def get_pdf(self, document_id: str) -> tuple[str, bytes]:
        with self._connect() as db:
            row = db.execute("SELECT filename,pdf FROM documents WHERE id=?", (document_id,)).fetchone()
        if not row:
            raise AppError("That document is no longer in the collection.", 404)
        return row["filename"], bytes(row["pdf"])

    def add(self, document_id: str, filename: str, pdf: bytes, pages: int,
            skipped_pages: list[int], chunks: list[Chunk], vectors: np.ndarray | None) -> tuple[dict, bool]:
        matrix = normalize_vectors(vectors) if vectors is not None else None
        if matrix is not None and matrix.shape[0] != len(chunks):
            raise AppError("The embedding count does not match the text chunks.", 503)
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            # Lock before checking duplicates/capacity; concurrent uploads stay atomic.
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT id,filename,pages,chunks,created_at,skipped_pages FROM documents WHERE id=?", (document_id,)).fetchone()
            if existing:
                return self._document(existing), True
            if db.execute("SELECT COUNT(*) FROM documents").fetchone()[0] >= 100:
                raise AppError("This starter supports up to 100 PDFs. Remove a document before adding another.", 413)
            if db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] + len(chunks) > 30_000:
                raise AppError("The collection has reached 30,000 chunks. Remove some documents first.", 413)
            if matrix is not None:
                dimension = str(matrix.shape[1])
                previous = db.execute("SELECT value FROM metadata WHERE key='dimension'").fetchone()
                if previous and previous[0] != dimension:
                    raise AppError("Embedding dimensions changed. Choose a new storage directory and re-upload your PDFs.", 409)
                db.execute("INSERT OR IGNORE INTO metadata(key,value) VALUES ('dimension',?)", (dimension,))
            db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
                       (document_id, filename, pages, len(chunks), created_at, json.dumps(skipped_pages), pdf))
            db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?)", [
                (c.chunk_id, document_id, c.page, c.text, c.token_count,
                 matrix[i].tobytes() if matrix is not None else None)
                for i, c in enumerate(chunks)
            ])
        return self.get_document(document_id), False

    def delete(self, document_id: str) -> None:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM documents WHERE id=?", (document_id,))
            if not cursor.rowcount:
                raise AppError("That document is no longer in the collection.", 404)
            if not db.execute("SELECT 1 FROM documents LIMIT 1").fetchone():
                db.execute("DELETE FROM metadata WHERE key='dimension'")

    def chunk_rows(self, document_ids: list[str] | None = None) -> list[dict]:
        if document_ids == []:
            return []
        query = """SELECT c.chunk_id,c.document_id,c.page,c.text,c.embedding,d.filename
                   FROM chunks c JOIN documents d ON d.id=c.document_id"""
        parameters = []
        if document_ids is not None:
            query += " WHERE c.document_id IN (" + ",".join("?" for _ in document_ids) + ")"
            parameters = document_ids
        query += " ORDER BY c.document_id,c.page,c.chunk_id"
        with self._connect() as db:
            rows = db.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def semantic_search(self, vector: np.ndarray, document_ids: list[str] | None,
                        top_k: int, min_similarity: float) -> list[dict]:
        rows = self.chunk_rows(document_ids)
        if not rows:
            return []
        query = normalize_vectors(np.asarray(vector).reshape(1, -1))[0]
        if any(row["embedding"] is None for row in rows):
            raise AppError("This index contains incompatible embeddings. Use a new storage directory.", 409)
        stored = [np.frombuffer(row["embedding"], dtype="<f4") for row in rows]
        if any(len(v) != len(query) or not np.isfinite(v).all() for v in stored):
            raise AppError("The saved embeddings do not match this model. Re-index in a new storage directory.", 409)
        scores = np.stack(stored) @ query
        order = np.argsort(-scores, kind="stable")
        matches = []
        for index in order:
            score = float(scores[index])
            if score < min_similarity:
                continue
            row = {key: value for key, value in rows[index].items() if key != "embedding"}
            row["score"] = round(min(1.0, max(-1.0, score)), 6)
            matches.append(row)
            if len(matches) == top_k:
                break
        return matches
