"""Extract physical PDF pages and build overlapping, traceable text chunks."""

from dataclasses import dataclass
from io import BytesIO
import re
from typing import Any

from pypdf import PdfReader

from .errors import AppError


@dataclass(frozen=True)
class PageText:
    page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    page: int
    text: str
    token_count: int


def safe_filename(name: str) -> str:
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()[:180]
    return name or "document.pdf"


def extract_pages(data: bytes, *, max_pages: int = 500) -> tuple[list[PageText], int, list[int]]:
    if not data or b"%PDF-" not in data[:1024]:
        raise AppError("This file is not a readable PDF. Choose a .pdf document.")
    try:
        reader = PdfReader(BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise AppError("This PDF is password protected. Upload an unlocked copy.")
        page_count = len(reader.pages)
        if page_count > max_pages:
            raise AppError(f"This PDF has {page_count} pages; the limit is {max_pages}.", 413)
        if page_count == 0:
            raise AppError("This PDF has no pages.")
        pages, skipped = [], []
        total_chars = 0
        for page_number, page in enumerate(reader.pages, start=1):
            # Compressed PDFs can expand far beyond their upload size. This check
            # limits extraction work, but is not a sandbox for hostile PDF files.
            contents = page.get_contents()
            if contents is not None and len(contents.get_data()) > 10_000_000:
                raise AppError(f"PDF page {page_number} is too complex to process. Try a simpler export.", 413)
            text = (page.extract_text() or "").replace("\x00", "").strip()
            total_chars += len(text)
            if len(text) > 100_000 or total_chars > 2_000_000:
                raise AppError("This PDF contains too much text for this small local project. Split it into smaller PDFs.", 413)
            if not text:
                skipped.append(page_number)
            else:
                pages.append(PageText(page_number, text))
    except AppError:
        raise
    except Exception as exc:
        raise AppError("The PDF could not be read. Export a fresh, unlocked PDF and try again.") from exc
    if not pages:
        raise AppError("No selectable text was found. Scanned/image-only PDFs need OCR before upload.")
    return pages, page_count, skipped


class DemoTokenizer:
    """Whitespace offsets for the explicitly labeled, model-free demo only."""

    def __call__(self, text: str, **_: Any) -> dict:
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 0


def create_chunks(pages: list[PageText], document_id: str, tokenizer: Any,
                  chunk_tokens: int = 200, overlap: int = 40,
                  max_sequence_length: int = 256) -> list[Chunk]:
    if chunk_tokens <= 0 or not 0 <= overlap < chunk_tokens:
        raise AppError("Chunk size must be positive and overlap smaller than chunk size.")
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    if chunk_tokens + special_tokens > max_sequence_length:
        raise AppError("Chunk size exceeds the embedding model's token limit. Reduce chunk_tokens in config.toml.")
    chunks = []
    for page in pages:
        # Tokenization alone does not run the transformer. Avoid the misleading
        # long-input warning while retaining every token before we split the page.
        encoded = tokenizer(page.text, add_special_tokens=False, truncation=False,
                            return_offsets_mapping=True, verbose=False)
        offsets = encoded["offset_mapping"]
        start = 0
        page_chunk = 0
        while start < len(offsets):
            end = min(start + chunk_tokens, len(offsets))
            # Keep each excerpt small even for unusual tokenizers or PDFs.
            while end > start + 1 and offsets[end - 1][1] - offsets[start][0] > 1800:
                end -= 1
            text = page.text[offsets[start][0]:offsets[end - 1][1]].strip()
            if len(text) > 1800:
                raise AppError("The PDF contains unusually long unbroken text. Try a cleaner text export.")
            if text:
                chunks.append(Chunk(f"{document_id}:{page.page}:{page_chunk}", page.page, text, end - start))
                page_chunk += 1
            if end == len(offsets):
                break
            start = max(start + 1, end - overlap)
    if not chunks:
        raise AppError("No usable text chunks could be created from this PDF.")
    if len(chunks) > 10_000:
        raise AppError("This document creates too many chunks. Split it into smaller PDFs.", 413)
    return chunks
