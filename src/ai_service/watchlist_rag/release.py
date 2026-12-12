"""
release.py - phase C (full load), D (checks + alias switch) and E (updates).

Versions: collections `watchlist_v1`, `watchlist_v2`, ... The alias `watchlist` points at the live one.

  build()    - if the live collection already holds exactly the current points: nothing to do.
             - otherwise fill the next version (an unreleased one is reused, so an interrupted run resumes),
               in slices to keep memory low, then read every point back and compare. Cached text is not re-embedded.
             - a delisted record or removed name is simply not written into the new version.
  release()  - self-retrieval test on a sample, then move the alias. The previous version is kept for rollback.
"""
from __future__ import annotations

import hashlib
import re
import time

from qdrant_client import QdrantClient
from qdrant_client.models import (CreateAlias, CreateAliasOperation, DeleteAlias, DeleteAliasOperation,
                                  PointIdsList)

from ai_service.watchlist_rag import search, store
from ai_service.watchlist_rag.embedder import CachedEmbedder
from ai_service.watchlist_rag.points import Point

SLICE = 2000
MAX_SHRINK = 0.10
SELF_TEST_SAMPLE = 400
SELF_TEST_PASS = 0.99
_VERSION = re.compile(r"^watchlist_v(\d+)$")


def versions(client: QdrantClient) -> list[int]:
    names = [c.name for c in client.get_collections().collections]
    return sorted(int(m.group(1)) for n in names if (m := _VERSION.match(n)))


def live_collection(client: QdrantClient) -> str | None:
    return next((a.collection_name for a in client.get_aliases().aliases if a.alias_name == search.ALIAS), None)


def is_current(client: QdrantClient, name: str, points: list[Point], embed_model: str) -> bool:
    """True if the collection holds exactly these points with these labels."""
    if client.count(name, exact=True).count != len(points):
        return False
    stored = store.stored_payloads(client, name)
    return all(stored.get(p.point_id) == p.payload(embed_model) for p in points)


def build(client: QdrantClient, points: list[Point], embedder: CachedEmbedder, dimensions: int,
          allow_shrink: bool = False, log=print) -> dict:
    live = live_collection(client)
    if live and is_current(client, live, points, embedder.name):
        return {"changed": False, "collection": live, "points": len(points), "texts_sent_to_api": 0}
    if live and not allow_shrink:
        before = client.count(live, exact=True).count
        if len(points) < before * (1 - MAX_SHRINK):
            raise ValueError(f"{len(points)} points against {before} live (more than 10% fewer). "
                             f"Check the data, or use --allow-shrink.")

    existing = versions(client)
    live_number = int(_VERSION.match(live).group(1)) if live else 0
    unreleased = existing and existing[-1] > live_number
    number = existing[-1] if unreleased else (existing[-1] + 1 if existing else 1)
    name = f"watchlist_v{number}"
    created = store.ensure_collection(client, name, dimensions)
    log(f"{'creating' if created else 'resuming'} {name}")

    def slices():
        for start in range(0, len(points), SLICE):
            part = points[start:start + SLICE]
            vectors = embedder.embed([p.text for p in part])
            yield start + len(part), [store.to_struct(p, v, embedder.name) for p, v in zip(part, vectors)]

    started = time.time()
    for done, structs in slices():
        for i in range(0, len(structs), 256):
            client.upsert(name, points=structs[i:i + 256], wait=True)
        log(f"loaded {done:>6}/{len(points)}  embedded in this run: {embedder.sent}  "
            f"{time.time() - started:.0f}s")
    sent = embedder.sent

    stale = list(store.stored_ids(client, name) - {p.point_id for p in points})
    if stale:
        client.delete(name, points_selector=PointIdsList(points=stale), wait=True)

    log("reading every point back")
    problems: dict[str, int] = {}
    for _, structs in slices():                                   # vectors now come from the cache
        for key, bad in store.check(client, name, structs, whole_collection=False).items():
            problems[key] = problems.get(key, 0) + len(bad)
    count = client.count(name, exact=True).count
    if count != len(points) or any(problems.values()):
        raise ValueError(f"{name} failed verification: {count}/{len(points)} points, {problems}")
    return {"changed": True, "collection": name, "points": count, "texts_sent_to_api": sent,
            "texts_sent_during_check": embedder.sent - sent, "stale_points_removed": len(stale), "checks": problems}


def wait_until_indexed(client: QdrantClient, name: str, timeout_s: float = 900) -> str:
    deadline = time.time() + timeout_s
    while True:
        status = str(client.get_collection(name).status).split(".")[-1].lower()
        if status == "green":
            return status
        if time.time() > deadline:
            raise ValueError(f"{name} is still '{status}' after {timeout_s:.0f}s")
        time.sleep(5)


def self_test(client: QdrantClient, name: str, points: list[Point], embedder: CachedEmbedder,
              sample: int = SELF_TEST_SAMPLE) -> dict:
    """Search for published names exactly as listed: the owning record must be among the first 10.

    (Several records can share one name, so first place is reported but not required.)"""
    names = [p for p in points if p.name_kind != "profile"]
    names.sort(key=lambda p: hashlib.sha256(p.point_id.encode()).hexdigest())
    chosen = names[:sample]
    vectors = embedder.embed([p.text for p in chosen])
    result: dict = {"queries": len(chosen), "misses": {}}
    for mode in search.MODES:
        top1 = top10 = 0
        misses = []
        for point, vector in zip(chosen, vectors):
            found = [c.record_id for c in search.search(client, mode, point.name, vector, collection=name)]
            top1 += found[:1] == [point.record_id]
            if point.record_id in found:
                top10 += 1
            else:
                misses.append(f"{point.record_id} {point.name}")
        result[mode] = {"recall@1": round(top1 / len(chosen), 4), "recall@10": round(top10 / len(chosen), 4)}
        result["misses"][mode] = misses[:10]
    result["passed"] = result["hybrid"]["recall@10"] >= SELF_TEST_PASS
    return result


def switch_alias(client: QdrantClient, name: str) -> str | None:
    """Point the alias at `name` in one atomic operation. Returns the previous collection."""
    previous = live_collection(client)
    operations: list = []
    if previous:
        operations.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=search.ALIAS)))
    operations.append(CreateAliasOperation(create_alias=CreateAlias(collection_name=name, alias_name=search.ALIAS)))
    client.update_collection_aliases(change_aliases_operations=operations)
    return previous
