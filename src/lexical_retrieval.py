from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

from rank_bm25 import BM25Okapi

from .config import Settings
from .retrieval import SearchHit
from .vector_store import open_store


STOP_WORDS = frozenset("""
a an and are as at be been by did do does for from had has have how in is it of on or that the their to
was were what when where which who with would year over
à au aux avec cela ce ces cette chez combien dans de des du elle en est était étaient été et il la le les
leur leurs lui pour quel quelle quelles quels qui que se ses son sur un une y d l t a par après avant
""".split())
TOKEN = re.compile(
    r"\b10-k\b|[+\-−]?[$€£]?(?:\d{1,3}(?:[ ,.]\d{3})+|\d+)(?:[.,]\d+)?(?:[ \t]*%)?"
    r"|[^\W\d_][^\W_]*(?:[&.-][^\W_]+)*", re.UNICODE,
)
YEAR = re.compile(r"(?:19|20)\d{2}\Z")


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens = []
    for token in TOKEN.findall(normalized):
        if token in STOP_WORDS:
            continue
        if token[0].isdigit() or token[0] in "+-−$€£":
            token = token.replace(" ", "").replace("−", "-")
            if token.endswith("%"):
                token = token.replace(",", ".")
            elif re.fullmatch(r"[+\-$€£]*\d{1,3}(?:[,.]\d{3})+", token):
                token = token.replace(",", "").replace(".", "")
            token = token.lstrip("+").replace(",", ".")
        tokens.append(token)
    return tokens


@dataclass(frozen=True)
class LexicalMatch:
    hit: SearchHit
    score: float
    rank: int


class LexicalIndex:
    def __init__(self, hits: list[SearchHit]) -> None:
        unique = {}
        for hit in hits:
            unique.setdefault(hit.chunk_id, hit)
        self.hits = list(unique.values())
        corpus = [tokenize(hit.text) for hit in self.hits]
        self.model = BM25Okapi(corpus) if any(corpus) else None

    def search(self, question: str, limit: int) -> list[LexicalMatch]:
        if limit < 1:
            raise ValueError("Le nombre de candidats BM25 doit être positif.")
        if self.model is None:
            return []
        terms = list(dict.fromkeys(tokenize(question)))
        meaningful = {term for term in terms if not YEAR.fullmatch(term)} & self.model.idf.keys()
        if not meaningful:
            return []
        scores = self.model.get_scores(terms)
        indices = [i for i, terms_in_document in enumerate(self.model.doc_freqs)
                   if meaningful.intersection(terms_in_document)]
        indices.sort(key=lambda i: (-scores[i], self.hits[i].chunk_id))
        return [LexicalMatch(self.hits[i], float(scores[i]), rank) for rank, i in enumerate(indices[:limit], 1)]


@lru_cache(maxsize=4)
def get_lexical_index(vector_db_dir: Path, collection: str) -> LexicalIndex:
    settings = Settings(vector_db_dir=vector_db_dir, collection=collection)
    hits = []
    with open_store(settings) as store:
        offset = None
        while True:
            points, offset = store.client.scroll(collection, limit=256, offset=offset, with_vectors=False, with_payload=True)
            hits.extend(SearchHit(chunk_id=str(point.id), score=None, **point.payload) for point in points)
            if offset is None:
                break
    return LexicalIndex(hits)
