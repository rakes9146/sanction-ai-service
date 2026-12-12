"""
embedder.py - dense vectors for many texts: batched, retried and cached.

Cache: a SQLite file keyed by (model, dimensions, text hash). A text that was embedded before is never sent again, so
re-running is free and an interrupted run continues where it stopped.
Retries: the OpenAI client retries rate limits and server errors with exponential back-off (`max_retries`).
"""
from __future__ import annotations

import hashlib
import sqlite3
from array import array
from pathlib import Path
from typing import Callable

SendBatch = Callable[[list[str]], list[list[float]]]


def openai_sender(settings) -> SendBatch:
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url or None,
                    timeout=settings.llm_timeout_s, max_retries=6)

    def send(texts: list[str]) -> list[list[float]]:
        response = client.embeddings.create(model=settings.openai_embedding_model, input=texts,
                                            dimensions=settings.watchlist_embedding_dimensions)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    return send


class CachedEmbedder:
    def __init__(self, send: SendBatch, model: str, dimensions: int, cache_path: Path, batch_size: int = 256) -> None:
        self.send, self.model, self.dimensions, self.batch_size = send, model, dimensions, batch_size
        self.name = f"openai:{model}:{dimensions}"
        self.sent = 0          # texts sent to the API in this run
        self.api_calls = 0
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        ignore = cache_path.parent / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")      # cache and reports are never committed
        self.db = sqlite3.connect(cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (model TEXT, hash TEXT, vector BLOB, "
                        "PRIMARY KEY (model, hash))")

    def _get(self, key: str) -> list[float] | None:
        row = self.db.execute("SELECT vector FROM vectors WHERE model=? AND hash=?", (self.name, key)).fetchone()
        if row is None:
            return None
        values = array("f")
        values.frombytes(row[0])
        return values.tolist()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in the same order."""
        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        found: dict[str, list[float]] = {}
        missing: dict[str, str] = {}                          # hash -> text, duplicates sent once
        for key, text in zip(keys, texts):
            if key in found or key in missing:
                continue
            vector = self._get(key)
            if vector is None:
                missing[key] = text
            else:
                found[key] = vector

        todo = list(missing.items())
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            vectors = self.send([text for _, text in batch])
            if len(vectors) != len(batch) or any(len(v) != self.dimensions for v in vectors):
                raise ValueError("the embedding service returned the wrong number or size of vectors")
            self.api_calls += 1
            self.sent += len(batch)
            with self.db:                                     # saved per batch: an interrupted run keeps its work
                self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?,?,?)",
                                    [(self.name, key, array("f", v).tobytes()) for (key, _), v in zip(batch, vectors)])
            found.update({key: v for (key, _), v in zip(batch, vectors)})
        return [found[key] for key in keys]

    def close(self) -> None:
        self.db.close()
