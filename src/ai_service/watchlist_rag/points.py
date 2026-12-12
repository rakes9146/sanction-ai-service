"""
points.py - turn one watchlist record (a MongoDB document) into search points.

One point per name (primary, alias, weak alias, original script) plus one `profile` point (the record's
`embedding_text`). Within a record the same text is used once; the first kind in that order wins.
"""
from __future__ import annotations

import hashlib
import unicodedata
import uuid
from dataclasses import dataclass

COLLECTIONS = ("watchlist_individuals", "watchlist_organizations", "watchlist_vessels", "watchlist_aircraft")
NAME_KINDS = ("primary", "alias", "weak_alias", "original_script", "profile")


def dense_text(text: str, kind: str) -> str:
    """The exact string sent to the embedding model. Names are case-folded so 'ABBAS' and 'Abbas' embed alike;
    the profile sentence is left as written. A query must be prepared the same way."""
    text = " ".join(unicodedata.normalize("NFC", text).split())
    return text if kind == "profile" else text.casefold()


@dataclass(frozen=True)
class Point:
    point_id: str
    record_id: str
    entity_type: str
    source: str
    name_kind: str
    name: str                 # as published, for display and rescoring
    text: str                 # what is embedded
    countries: tuple[str, ...]
    sanction_programs: tuple[str, ...]
    list_version: str

    @property
    def text_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def payload(self, embed_model: str) -> dict:
        return {
            "record_id": self.record_id, "entity_type": self.entity_type, "source": self.source,
            "name_kind": self.name_kind, "name": self.name, "countries": list(self.countries),
            "sanction_programs": list(self.sanction_programs), "list_version": self.list_version,
            "text_hash": self.text_hash, "embed_model": embed_model,
        }


def points_of(record: dict) -> list[Point]:
    names = (
        ("primary", [record["primary_name"]]),
        ("alias", record["aliases"]),
        ("weak_alias", record["weak_aliases"]),
        ("original_script", record["original_script_names"]),
        ("profile", [record["embedding_text"]]),
    )
    result: list[Point] = []
    seen: set[str] = set()
    for kind, values in names:
        for value in values:
            text = dense_text(value, kind)
            if not text or text.casefold() in seen:
                continue
            seen.add(text.casefold())
            # same record + kind + text -> same id, so loading twice updates instead of duplicating
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"watchlist:{record['record_id']}:{kind}:{text}"))
            result.append(Point(
                point_id=point_id, record_id=record["record_id"], entity_type=record["entity_type"],
                source=record["source"], name_kind=kind, name=value, text=text,
                countries=tuple(record["countries"]), sanction_programs=tuple(record["sanction_programs"]),
                list_version=record["list_version"],
            ))
    return result
