"""
store.py - the watchlist collection in Qdrant: create it, load it, check what was stored. No searching.
"""
from __future__ import annotations

import math

from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, Modifier, PayloadSchemaType, PointIdsList, PointStruct, ScalarQuantization,
                                  ScalarQuantizationConfig, ScalarType, SparseVector, SparseVectorParams, VectorParams)

from ai_service.watchlist_rag.points import Point
from ai_service.watchlist_rag.sparse import sparse_vector

DENSE = "dense"
SPARSE = "trigram"
INDEXED_FIELDS = ("record_id", "entity_type", "source", "name_kind", "countries", "sanction_programs", "list_version")


def ensure_collection(client: QdrantClient, name: str, dimensions: int, recreate: bool = False) -> bool:
    """Create the collection if needed. Returns True if it was created. Never deletes unless `recreate` is True."""
    if client.collection_exists(name):
        if not recreate:
            size = client.get_collection(name).config.params.vectors[DENSE].size
            if size != dimensions:
                raise ValueError(f"collection {name} has {size} dimensions, settings ask for {dimensions}; "
                                 f"use --recreate to rebuild it")
            _index_payload(client, name)          # in case an earlier run stopped half way
            return False
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={DENSE: VectorParams(size=dimensions, distance=Distance.COSINE, on_disk=True)},
        sparse_vectors_config={SPARSE: SparseVectorParams(modifier=Modifier.IDF)},   # profile points have none
        # int8 copy in memory, full vectors on disk
        quantization_config=ScalarQuantization(scalar=ScalarQuantizationConfig(type=ScalarType.INT8, always_ram=True)),
    )
    _index_payload(client, name)
    return True


def _index_payload(client: QdrantClient, name: str) -> None:
    for field in INDEXED_FIELDS:
        client.create_payload_index(name, field, field_schema=PayloadSchemaType.KEYWORD)


def stored_payloads(client: QdrantClient, name: str) -> dict[str, dict]:
    """{point id: payload} for the whole collection."""
    found: dict[str, dict] = {}
    offset = None
    while True:
        batch, offset = client.scroll(name, limit=1000, offset=offset, with_payload=True, with_vectors=False)
        found.update({str(p.id): p.payload for p in batch})
        if offset is None:
            return found


def to_struct(point: Point, dense: list[float], embed_model: str) -> PointStruct:
    vectors: dict = {DENSE: dense}
    if point.name_kind != "profile":                       # a sentence would pollute the spelling statistics
        indices, values = sparse_vector(point.name)
        if indices:
            vectors[SPARSE] = SparseVector(indices=indices, values=values)
    return PointStruct(id=point.point_id, vector=vectors, payload=point.payload(embed_model))


def stored_ids(client: QdrantClient, name: str) -> set[str]:
    ids: set[str] = set()
    offset = None
    while True:
        batch, offset = client.scroll(name, limit=1000, offset=offset, with_payload=False, with_vectors=False)
        ids.update(str(p.id) for p in batch)
        if offset is None:
            return ids


def load(client: QdrantClient, name: str, structs: list[PointStruct], batch_size: int = 256) -> int:
    """Upsert all points and remove any that are no longer wanted. Returns the number removed."""
    for start in range(0, len(structs), batch_size):
        client.upsert(name, points=structs[start:start + batch_size], wait=True)
    stale = list(stored_ids(client, name) - {str(s.id) for s in structs})
    if stale:
        client.delete(name, points_selector=PointIdsList(points=stale), wait=True)
    return len(stale)


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def check(client: QdrantClient, name: str, structs: list[PointStruct],
          whole_collection: bool = True) -> dict[str, list[str]]:
    """Read every point back by id and compare it with what was sent. Returns {check name: [failing ids]}.

    `whole_collection=False` checks only these points (used when a large load is verified in slices)."""
    wanted = {str(s.id): s for s in structs}
    problems: dict[str, list[str]] = {k: [] for k in
                                      ("same point ids", "payload matches", "dense vector matches",
                                       "sparse vector matches")}
    if whole_collection:
        problems["same point ids"] = sorted(stored_ids(client, name) ^ set(wanted))
    ids = list(wanted)
    for start in range(0, len(ids), 256):
        asked = ids[start:start + 256]
        returned = client.retrieve(name, ids=asked, with_payload=True, with_vectors=True)
        if not whole_collection:
            problems["same point ids"] += sorted(set(asked) - {str(p.id) for p in returned})
        for got in returned:
            point_id, want = str(got.id), wanted[str(got.id)]
            if got.payload != want.payload:
                problems["payload matches"].append(point_id)
            dense = got.vector.get(DENSE)
            if (dense is None or len(dense) != len(want.vector[DENSE])
                    or _cosine(dense, want.vector[DENSE]) < 0.9999):
                problems["dense vector matches"].append(point_id)
            sent, kept = want.vector.get(SPARSE), got.vector.get(SPARSE)
            same = (sent is None and (kept is None or not kept.indices)) or (
                sent is not None and kept is not None
                and dict(zip(kept.indices, kept.values)) == dict(zip(sent.indices, sent.values)))
            if not same:
                problems["sparse vector matches"].append(point_id)
    return problems
