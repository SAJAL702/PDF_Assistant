"""Read plain TOML settings; paths are relative to this project, not the terminal."""

from dataclasses import dataclass
import os
from pathlib import Path
import tomllib
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path = PROJECT_ROOT / "data"
    chat_model: str = "llama3.2:3b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ollama_url: str = "http://127.0.0.1:11434"
    offline: bool = False
    demo: bool = False
    chunk_tokens: int = 200
    chunk_overlap: int = 40
    top_k: int = 5
    min_similarity: float = 0.25
    max_upload_mb: int = 20
    max_pages: int = 500

    def __post_init__(self):
        if not 16 <= self.chunk_tokens <= 240:
            raise ValueError("chunk_tokens must be between 16 and 240.")
        if not 0 <= self.chunk_overlap < self.chunk_tokens:
            raise ValueError("chunk_overlap must be smaller than chunk_tokens.")
        if not 1 <= self.top_k <= 8:
            raise ValueError("top_k must be between 1 and 8.")
        if not 0 <= self.min_similarity <= 1:
            raise ValueError("min_similarity must be between 0 and 1.")
        if not 1 <= self.max_upload_mb <= 100 or not 1 <= self.max_pages <= 1000:
            raise ValueError("Upload limits must be 1–100 MB and 1–1000 pages.")
        parsed = urlparse(self.ollama_url)
        if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
                or parsed.username or parsed.password or parsed.path not in {"", "/"}
                or parsed.query or parsed.fragment):
            raise ValueError("ollama_url must be an HTTP address on localhost (for example http://127.0.0.1:11434).")
        if not self.chat_model.strip() or not self.embedding_model.strip():
            raise ValueError("Model names cannot be empty.")
        if "cloud" in self.chat_model.lower():
            raise ValueError("Choose a local Ollama model. Cloud models are disabled in this project.")

    @property
    def database_path(self) -> Path:
        return self.data_dir / ("demo.sqlite3" if self.demo else "local.sqlite3")

    @property
    def index_signature(self) -> str:
        model = "keyword-demo-v1" if self.demo else self.embedding_model
        return f"v1|{model}|tokens={self.chunk_tokens}|overlap={self.chunk_overlap}|normalized"


def load_settings(*, demo: bool | None = None, config_path: Path | None = None) -> Settings:
    path = config_path or PROJECT_ROOT / "config.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    models = config.get("models", {})
    retrieval = config.get("retrieval", {})
    limits = config.get("limits", {})
    storage = config.get("storage", {})
    data_dir = Path(os.environ.get("RAG_DATA_DIR", storage.get("directory", "data")))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    return Settings(
        data_dir=data_dir,
        chat_model=models.get("chat", "llama3.2:3b"),
        embedding_model=models.get("embedding", "sentence-transformers/all-MiniLM-L6-v2"),
        ollama_url=models.get("ollama_url", "http://127.0.0.1:11434").rstrip("/"),
        offline=models.get("offline", False),
        demo=(os.environ.get("RAG_DEMO", "0") == "1") if demo is None else demo,
        chunk_tokens=retrieval.get("chunk_tokens", 200),
        chunk_overlap=retrieval.get("chunk_overlap", 40),
        top_k=retrieval.get("top_k", 5),
        min_similarity=retrieval.get("min_similarity", 0.25),
        max_upload_mb=limits.get("max_upload_mb", 20),
        max_pages=limits.get("max_pages", 500),
    )
