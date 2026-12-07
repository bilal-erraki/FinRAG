from functools import lru_cache
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from .config import EMBEDDING_DIMENSION, MODEL_NAME, MODEL_REVISION, PASSAGE_PREFIX, QUERY_PREFIX


class E5Embedder:
    def __init__(self, device: str, cpu_threads: int) -> None:
        if device == "cpu":
            torch.set_num_threads(cpu_threads)
        # Un snapshot complet de la révision épinglée permet un démarrage réellement hors ligne.
        weights = try_to_load_from_cache(MODEL_NAME, "model.safetensors", revision=MODEL_REVISION)
        snapshot = Path(weights).parent if isinstance(weights, str) else None
        local = snapshot is not None and all((snapshot / name).is_file() for name in (
            "config.json", "modules.json", "1_Pooling/config.json", "tokenizer.json", "tokenizer_config.json",
        ))
        self.model = SentenceTransformer(
            str(snapshot) if local else MODEL_NAME, revision=MODEL_REVISION, device=device,
            local_files_only=local, model_kwargs={"use_safetensors": True},
        )
        if self.model.get_sentence_embedding_dimension() != EMBEDDING_DIMENSION:
            raise RuntimeError("Le modèle ne produit pas la dimension d'embedding attendue.")

    @property
    def max_seq_length(self) -> int:
        return self.model.max_seq_length

    def token_count(self, text: str, *, special_tokens: bool = False) -> int:
        return len(self.model.tokenizer.encode(
            text, add_special_tokens=special_tokens, truncation=False, verbose=False
        ))

    def _encode(self, inputs: list[str], batch_size: int) -> np.ndarray:
        if any(self.token_count(text, special_tokens=True) > self.max_seq_length for text in inputs):
            raise ValueError(f"Un texte dépasse la limite E5 de {self.max_seq_length} tokens.")
        return self.model.encode(
            inputs, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )

    def embed_passages(self, passages: list[str], batch_size: int) -> np.ndarray:
        if not passages:
            return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
        return self._encode([PASSAGE_PREFIX + passage for passage in passages], batch_size)

    def embed_query(self, question: str) -> np.ndarray:
        question = question.strip()
        if not question:
            raise ValueError("La question doit contenir du texte.")
        return self._encode([QUERY_PREFIX + question], batch_size=1)[0]


@lru_cache(maxsize=1)
def get_embedder(device: str = "cpu", cpu_threads: int = 4) -> E5Embedder:
    return E5Embedder(device=device, cpu_threads=cpu_threads)
