from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from sentence_transformers import CrossEncoder
import torch

from .retrieval import SearchHit


RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANKER_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


@dataclass(frozen=True)
class PairScore:
    score: float
    input_tokens: int
    truncated: bool


class Reranker:
    def __init__(self, model: CrossEncoder, max_length: int) -> None:
        self.model = model
        self.max_length = max_length

    def score(self, question: str, hits: list[SearchHit], batch_size: int) -> list[PairScore]:
        if not hits:
            return []
        tokenizer = self.model.tokenizer
        pairs = [(question, hit.text) for hit in hits]
        lengths = tokenizer([question] * len(hits), [hit.text for hit in hits], truncation=False,
                            padding=False, add_special_tokens=True, return_length=True, verbose=False)["length"]
        scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        return [PairScore(float(score), length, length > self.max_length)
                for score, length in zip(scores, lengths, strict=True)]


@lru_cache(maxsize=1)
def get_reranker(max_length: int = 512, cpu_threads: int = 4) -> Reranker:
    if not 8 <= max_length <= 512 or cpu_threads < 1:
        raise ValueError("Paramètres de longueur ou de threads invalides pour le Cross-Encoder.")
    torch.set_num_threads(cpu_threads)
    weights = try_to_load_from_cache(RERANKER_MODEL, "model.safetensors", revision=RERANKER_REVISION)
    snapshot = Path(weights).parent if isinstance(weights, str) else None
    local = snapshot is not None and all((snapshot / name).is_file() for name in (
        "config.json", "tokenizer.json", "tokenizer_config.json",
    ))
    model = CrossEncoder(
        str(snapshot) if local else RERANKER_MODEL, revision=RERANKER_REVISION, device="cpu",
        local_files_only=local, max_length=max_length, activation_fn=torch.nn.Identity(),
        model_kwargs={"use_safetensors": True},
    )
    return Reranker(model, max_length)
