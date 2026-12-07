from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from .llm import TRANSLATION_INSTRUCTION, TranslationResponse


PROMPT_VERSION = sha256(TRANSLATION_INSTRUCTION.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Translation:
    text: str | None
    cache_hit: bool
    seconds: float
    api_seconds: float | None = None
    model_version: str | None = None
    token_usage: dict[str, int] | None = None
    error_code: str | None = None


class QueryTranslator:
    def __init__(self, path: Path, model: str, generate: Callable[[str], TranslationResponse] | None = None) -> None:
        self.path = path
        self.model = model
        self.generate = generate
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS translations (
                model TEXT, prompt_version TEXT, question TEXT, payload TEXT NOT NULL,
                PRIMARY KEY (model, prompt_version, question)
            )""")

    def translate(self, question: str) -> Translation:
        started = perf_counter()
        key = (self.model, PROMPT_VERSION, question)
        with closing(sqlite3.connect(self.path)) as db:
            cached = db.execute("SELECT payload FROM translations WHERE model=? AND prompt_version=? AND question=?",
                                key).fetchone()
        if cached:
            return Translation(cache_hit=True, seconds=perf_counter() - started, **json.loads(cached[0]))
        if self.generate is None:
            return Translation(None, False, perf_counter() - started, error_code="translation_cache_miss")

        api_started = perf_counter()
        response = self.generate(question)
        payload = dict(text=response.text, api_seconds=perf_counter() - api_started, model_version=response.model_version,
                       token_usage=response.usage, error_code=response.error_code)
        if response.text and response.error_code is None:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("INSERT OR IGNORE INTO translations VALUES (?, ?, ?, ?)", (*key, json.dumps(payload)))
                saved = db.execute("SELECT payload FROM translations WHERE model=? AND prompt_version=? AND question=?",
                                   key).fetchone()
            if json.loads(saved[0])["text"] != response.text:
                # Une autre instance a inséré une traduction pendant l’appel réseau.
                payload["text"] = json.loads(saved[0])["text"]
        return Translation(cache_hit=False, seconds=perf_counter() - started, **payload)
