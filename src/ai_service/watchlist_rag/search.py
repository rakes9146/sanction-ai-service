"""
search.py - candidate retrieval from Qdrant: dense, sparse or both fused with RRF, one result per record.

Used by the release checks and the evaluation. The running AI service does not use it. It returns CANDIDATES only;
a score here is never a screening decision.
"""
from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import (FieldCondition, Filter, Fusion, FusionQuery, MatchAny, Prefetch, SparseVector)

from ai_service.watchlist_rag.points import dense_text
from ai_service.watchlist_rag.sparse import sparse_vector
from ai_service.watchlist_rag.store import DENSE, SPARSE

ALIAS = "watchlist"
MODES = ("dense", "sparse", "hybrid")
PREFETCH = 100          # points taken from each search before fusing and grouping


@dataclass(frozen=True)
class Candidate:
    record_id: str
    score: float
    name: str
    name_kind: str
    entity_type: str


def query_text(name: str) -> str:
    """A searched name is prepared exactly like a stored name."""
    return dense_text(name, "primary")


def search(client: QdrantClient, mode: str, name: str, dense: list[float] | None = None, limit: int = 10,
           collection: str = ALIAS, exclude_kinds: tuple[str, ...] = ()) -> list[Candidate]:
    """`dense` is the embedding of query_text(name); needed for the dense and hybrid modes."""
    if mode not in MODES:
        raise ValueError(f"unknown search mode {mode}")
    flt = Filter(must_not=[FieldCondition(key="name_kind", match=MatchAny(any=list(exclude_kinds)))]) \
        if exclude_kinds else None
    indices, values = sparse_vector(name)
    sparse = SparseVector(indices=indices, values=values) if indices else None

    common = {"collection_name": collection, "group_by": "record_id", "limit": limit, "group_size": 1,
              "with_payload": ["name", "name_kind", "entity_type"]}
    if mode == "hybrid" and sparse is not None:
        response = client.query_points_groups(
            prefetch=[Prefetch(query=dense, using=DENSE, limit=PREFETCH, filter=flt),
                      Prefetch(query=sparse, using=SPARSE, limit=PREFETCH, filter=flt)],
            query=FusionQuery(fusion=Fusion.RRF), **common)
    elif mode == "sparse":
        if sparse is None:
            return []
        response = client.query_points_groups(query=sparse, using=SPARSE, query_filter=flt, **common)
    else:
        response = client.query_points_groups(query=dense, using=DENSE, query_filter=flt, **common)

    return [Candidate(record_id=str(g.id), score=g.hits[0].score, name=g.hits[0].payload["name"],
                      name_kind=g.hits[0].payload["name_kind"], entity_type=g.hits[0].payload["entity_type"])
            for g in response.groups]
