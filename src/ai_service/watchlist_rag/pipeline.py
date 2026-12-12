"""
pipeline.py - phase A (build points, no embedding) and phase B (pilot load of about 500 records).

MongoDB is only read. The full load and the release are in release.py.
"""
from __future__ import annotations

import hashlib
import unicodedata
from collections import Counter
from typing import Iterable

from ai_service.watchlist_rag.points import COLLECTIONS, NAME_KINDS, Point, points_of
from ai_service.watchlist_rag.sparse import name_key, sparse_vector

# pilot size per entity type
PILOT_QUOTA = {"INDIVIDUAL": 220, "ORGANISATION": 200, "VESSEL": 50, "AIRCRAFT": 30}
PILOT_PER_SCRIPT = 8
# records used in the demo and the document: always part of the pilot
PILOT_ALWAYS = ("OFAC_2674", "OFAC_36", "UN_QDi.335", "UN_KPe.003", "OFAC_15036", "OFAC_4238", "OFAC_15432")


def read_records(db) -> list[dict]:
    records: list[dict] = []
    for name in COLLECTIONS:
        rows = list(db[name].find({}, {"_id": 0}))
        if not rows:
            raise ValueError(f"MongoDB collection {name} is empty; load the watchlists first")
        records += rows
    return records


def scripts_of(record: dict) -> set[str]:
    """Writing systems of the original-script names, e.g. {'ARABIC', 'CYRILLIC'}."""
    found = set()
    for name in record["original_script_names"]:
        for char in name:
            if char.isalpha():
                found.add(unicodedata.name(char, "UNKNOWN").split()[0])
    return found - {"LATIN"}


# --------------------------------------------------------------------------- phase A

def build_report(records: list[dict]) -> tuple[list[Point], dict, list[str]]:
    """All points, a summary, and a list of problems (empty = phase A passed)."""
    points: list[Point] = []
    problems: list[str] = []
    for record in records:
        own = points_of(record)
        points += own
        kinds = Counter(p.name_kind for p in own)
        if kinds["primary"] != 1:
            problems.append(f"{record['record_id']}: no primary point")
        # every published name must be covered by some point of the record
        texts = {p.name.casefold() for p in own} | {p.text.casefold() for p in own}
        for name in [record["primary_name"], *record["aliases"], *record["weak_aliases"],
                     *record["original_script_names"]]:
            if " ".join(unicodedata.normalize("NFC", name).split()).casefold() not in texts:
                problems.append(f"{record['record_id']}: name has no point: {name!r}")
            # our name_key must agree with the one that wrote MongoDB
            if name_key(name) and name_key(name) not in record["name_keys"]:
                problems.append(f"{record['record_id']}: name_key differs for {name!r}")

    ids = Counter(p.point_id for p in points)
    problems += [f"duplicate point id {i}" for i, n in ids.items() if n > 1]
    no_sparse = [p for p in points if p.name_kind != "profile" and not sparse_vector(p.name)[0]]
    by_kind = Counter(p.name_kind for p in points)
    summary = {
        "records": len(records),
        "points": len(points),
        "by_name_kind": {k: by_kind[k] for k in NAME_KINDS},
        "by_entity_type": dict(Counter(p.entity_type for p in points)),
        "unique_texts": len({p.text for p in points}),
        "characters_to_embed": sum(len(t) for t in {p.text for p in points}),
        "names_without_trigrams": len(no_sparse),
        "list_versions": sorted({p.list_version for p in points}),
    }
    return points, summary, problems


# --------------------------------------------------------------------------- phase B

def _stable_order(records: Iterable[dict]) -> list[dict]:
    """A fixed pseudo-random order: the same data always gives the same pilot."""
    return sorted(records, key=lambda r: hashlib.sha256(r["record_id"].encode("utf-8")).hexdigest())


def select_pilot(records: list[dict], quota: dict[str, int] | None = None) -> list[dict]:
    """About 500 records: the demo records, every writing system, weak aliases, both sources, all four types."""
    quota = quota or PILOT_QUOTA
    ordered = _stable_order(records)
    chosen: dict[str, dict] = {r["record_id"]: r for r in ordered if r["record_id"] in PILOT_ALWAYS}

    def count(kind: str) -> int:
        return sum(r["entity_type"] == kind for r in chosen.values())

    def take(candidates: Iterable[dict], limit: int) -> None:
        added = 0
        for r in candidates:
            if added >= limit:
                return
            if r["record_id"] not in chosen and count(r["entity_type"]) < quota[r["entity_type"]]:
                chosen[r["record_id"]] = r
                added += 1

    for script in sorted({s for r in ordered for s in scripts_of(r)}):
        take((r for r in ordered if script in scripts_of(r)), PILOT_PER_SCRIPT)
    for kind, size in quota.items():
        of_kind = [r for r in ordered if r["entity_type"] == kind]
        take((r for r in of_kind if r["weak_aliases"]), size // 8)
        take((r for r in of_kind if r["source"] == "UN"), size // 5)
        take(of_kind, size)
    return list(chosen.values())
