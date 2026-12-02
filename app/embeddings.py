"""A lazy CPU embedding model: no download is triggered by opening the UI."""

import threading
import numpy as np

from .errors import AppError


class MiniLMEmbedder:
    def __init__(self, model_name: str, *, offline: bool = False):
        self.model_name = model_name
        self.offline = offline
        self._model = None
        self._lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer
                    self._model = SentenceTransformer(
                        self.model_name, device="cpu", trust_remote_code=False,
                        local_files_only=self.offline,
                    )
                except ImportError as exc:
                    raise AppError("The embedding packages are missing. Close the app and run setup_windows.bat, then start it again.", 503) from exc
                except Exception as exc:
                    hint = "Set offline = false in config.toml for the first download." if self.offline else "Check your internet connection for the first model download, then retry."
                    raise AppError(f"The embedding model could not be loaded. {hint}", 503) from exc
            return self._model

    @property
    def tokenizer(self):
        return self._load().tokenizer

    @property
    def max_sequence_length(self) -> int:
        return int(self._load().max_seq_length)

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            model = self._load()
            for text in texts:
                count = len(model.tokenizer(text, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])
                if count > model.max_seq_length:
                    raise AppError("A text or question exceeds the embedding model's token limit. Shorten the question or reduce chunk_tokens.")
            try:
                vectors = model.encode(texts, batch_size=32, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False)
            except Exception as exc:
                raise AppError("The embedding model could not process the text. Try a smaller PDF and check available memory.", 503) from exc
            return np.asarray(vectors, dtype=np.float32)
