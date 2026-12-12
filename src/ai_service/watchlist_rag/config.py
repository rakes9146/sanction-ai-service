"""
config.py - settings for watchlist ingestion.

Inherits the service `Settings`, so the OpenAI key and embedding model come from the same place the AI service uses
(config yml files / environment). The Qdrant server and the embedding size are shared with the running service; the fields below are for ingestion.
Override any of them with an environment variable of the same name in UPPER CASE.
"""
from __future__ import annotations

from pydantic import model_validator

from ai_service.config import Settings


class WatchlistSettings(Settings):
    watchlist_mongo_uri: str = "mongodb://localhost:27018/?directConnection=true"   # the docker-compose MongoDB
    # Override for ingestion only; by default the service's qdrant_url. Use 127.0.0.1, not localhost: the port is bound to IPv4 only, and on Windows
    # `localhost` tries IPv6 first, which added about 2 seconds to every request.
    watchlist_qdrant_url: str = ""                                                  # empty = qdrant_url
    watchlist_embedding_batch: int = 256
    watchlist_data_dir: str = "data/watchlist_rag"                                  # embedding cache and reports
    watchlist_pilot_collection: str = "watchlist_pilot_v1"

    @model_validator(mode="after")
    def _one_qdrant(self) -> "WatchlistSettings":
        self.watchlist_qdrant_url = self.watchlist_qdrant_url or self.qdrant_url
        return self

    def check_embedding_ready(self) -> None:
        missing = [n.upper() for n in ("openai_api_key", "openai_embedding_model") if not getattr(self, n)]
        if missing:
            raise ValueError("these settings are required for embedding but are empty: " + ", ".join(missing))
