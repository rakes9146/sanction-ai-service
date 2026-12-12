"""
lookup.py - what the AI agent reads from the watchlist: similar listed names (Qdrant, hybrid search) and the links between
listed parties (MongoDB).

Everything here is information for the reviewer and the model. It never confirms a match, never changes a score and never
clears a payment: matching stays in the screening service.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from rapidfuzz.distance import JaroWinkler

from ai_service.watchlist_rag import search
from ai_service.watchlist_rag.points import COLLECTIONS

RELATIONSHIPS = "watchlist_relationships"
RECORD_ID, SOURCE, PRIMARY_NAME, PROGRAMS = "record_id", "source", "primary_name", "sanction_programs"
FROM_ID = "from_record_id"
LINK_FIELDS = (FROM_ID, "from_name", "relationship", "to_record_id", "to_name")
SEARCH_MODE = "hybrid"
EMBEDDING_CACHE = 2048
MAX_LINKS = 10


class Watchlist(Protocol):
    def similar_names(self, name: str) -> list[dict]:
        """Listed parties with a name close to this one. Raises when the search is not available."""

    def linked_parties(self, record_ids: list[str]) -> list[dict]:
        """Published links of these listed parties."""


class NoWatchlist:
    """Used when the watchlist search is switched off (and by the tests)."""

    def similar_names(self, name: str) -> list[dict]:
        return []

    def linked_parties(self, record_ids: list[str]) -> list[dict]:
        return []


class QdrantWatchlist:
    def __init__(self, qdrant, database, send, limit: int, min_similarity: float) -> None:
        self._qdrant, self._db = qdrant, database
        self._limit, self._min = limit, min_similarity
        self._vector = lru_cache(maxsize=EMBEDDING_CACHE)(lambda text: send([text])[0])

    def similar_names(self, name: str) -> list[dict]:
        text = search.query_text(name)
        found = search.search(self._qdrant, SEARCH_MODE, name, self._vector(text), limit=self._limit)
        close = [(c, similarity(text, c.name)) for c in found]
        return [self._describe(name, c, score) for c, score in close if score >= self._min]

    def linked_parties(self, record_ids: list[str]) -> list[dict]:
        if not record_ids:
            return []
        cursor = self._db[RELATIONSHIPS].find({FROM_ID: {"$in": record_ids}}, {"_id": 0, **dict.fromkeys(LINK_FIELDS, 1)})
        return list(cursor.limit(MAX_LINKS))

    def _describe(self, searched: str, candidate, score: float) -> dict:
        wanted = {"_id": 0, **dict.fromkeys((PRIMARY_NAME, SOURCE, PROGRAMS), 1)}
        found = (self._db[c].find_one({RECORD_ID: candidate.record_id}, wanted) for c in COLLECTIONS)
        record = next((r for r in found if r), {})
        return {"searched": searched, "record_id": candidate.record_id, "source": record.get(SOURCE),
                "listed_name": record.get(PRIMARY_NAME) or candidate.name, "matched_name": candidate.name,
                "entity_type": candidate.entity_type, "programs": record.get(PROGRAMS) or [],
                "similarity": round(score, 2)}


def similarity(a: str, b: str) -> float:
    """Word-order independent spelling similarity, used only to leave out unrelated suggestions."""
    def ordered(text: str) -> str:
        return " ".join(sorted(text.casefold().split()))

    return JaroWinkler.similarity(ordered(a), ordered(b))


def make_watchlist(settings) -> Watchlist:
    """The search the settings ask for."""
    if not (settings.watchlist_search_enabled and settings.openai_api_key and settings.qdrant_url):
        return NoWatchlist()
    from pymongo import MongoClient
    from qdrant_client import QdrantClient

    from ai_service.watchlist_rag.embedder import openai_sender

    return QdrantWatchlist(QdrantClient(url=settings.qdrant_url, timeout=settings.qdrant_timeout_s),
                           MongoClient(settings.mongo_uri)[settings.watchlist_mongo_db], openai_sender(settings),
                           settings.watchlist_search_limit, settings.watchlist_search_min_similarity)
