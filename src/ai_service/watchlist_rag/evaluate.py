"""
evaluate.py - phase F: how often does retrieval return the right record?

The labelled queries are GENERATED from the lists (a name is altered; the owning record is the expected answer). That
measures robustness to these alterations. It is not a substitute for real payment names labelled by compliance staff.

Categories
    exact_primary / exact_alias   the published name
    typo                          one letter dropped, swapped, doubled or replaced
    word_order                    words reversed
    spelling                      common transliteration changes (ou/u, y/i, double letters, ...)
    missing_word                  one middle word left out (3 or more words)
    cross_script                  a non-Latin name searched with all non-Latin points hidden
"""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass

from qdrant_client import QdrantClient

from ai_service.watchlist_rag import search
from ai_service.watchlist_rag.embedder import CachedEmbedder
from ai_service.watchlist_rag.pipeline import scripts_of
from ai_service.watchlist_rag.sparse import name_key

PER_CATEGORY = 400
SEED = "watchlist-eval-1"
CUTOFFS = (1, 5, 10)
# made-up everyday names and businesses, meant to be unlisted: what does retrieval return for them?
UNRELATED = (
    "john smith", "maria garcia", "priya sharma", "wei zhang", "emma johnson", "carlos mendes", "anita desai",
    "peter novak", "fatima noor", "david wilson", "sunrise bakery", "green valley dairy", "blue ocean software",
    "lakshmi textiles", "northern lights bookshop", "city dental clinic", "happy paws veterinary",
    "silver oak furniture", "metro stationery supplies", "golden harvest foods",
)


@dataclass(frozen=True)
class Query:
    category: str
    text: str
    expected: frozenset        # record ids that count as correct
    entity_type: str
    script: str = ""


def _typo(name: str, rng: random.Random) -> str | None:
    spots = [i for i in range(1, len(name) - 1) if name[i].isalpha() and name[i + 1].isalpha()]
    if len(name) < 6 or not spots:
        return None
    i = rng.choice(spots)
    kind = rng.choice(("drop", "swap", "double", "replace"))
    if kind == "drop":
        return name[:i] + name[i + 1:]
    if kind == "swap":
        return name[:i] + name[i + 1] + name[i] + name[i + 2:]
    if kind == "double":
        return name[:i] + name[i] + name[i:]
    return name[:i] + rng.choice([c for c in "abcdefghijklmnopqrstuvwxyz" if c != name[i].lower()]) + name[i + 1:]


def _spelling(name: str, rng: random.Random) -> str | None:
    text = name.lower()
    swaps = [("ou", "u"), ("ee", "i"), ("y", "i"), ("kh", "h"), ("q", "k"), ("mm", "m"), ("ss", "s"), ("ll", "l"),
             ("ph", "f"), ("ei", "ey"), ("u", "o"), ("e", "a"), ("sh", "ch"), ("w", "v")]
    possible = [(a, b) for a, b in swaps if a in text]
    if not possible:
        return None
    for a, b in rng.sample(possible, min(2, len(possible))):
        text = text.replace(a, b, 1)
    return text if text != name.lower() else None


def _word_order(name: str, rng: random.Random) -> str | None:
    words = name.replace(",", " ").split()
    return " ".join(reversed(words)) if len(words) > 1 and words != words[::-1] else None


def _missing_word(name: str, rng: random.Random) -> str | None:
    words = name.replace(",", " ").split()
    if len(words) < 3:
        return None
    del words[rng.randrange(1, len(words) - 1)]
    return " ".join(words)


def build_queries(records: list[dict], per_category: int = PER_CATEGORY) -> list[Query]:
    owners: dict[str, set] = defaultdict(set)
    for r in records:
        for key in r["name_keys"]:
            owners[key].add(r["record_id"])
    ordered = sorted(records, key=lambda r: hashlib.sha256((SEED + r["record_id"]).encode()).hexdigest())
    queries: list[Query] = []

    def add(category: str, make, pool: list[dict]) -> None:
        made = 0
        for r in pool:
            if made >= per_category:
                return
            rng = random.Random(f"{SEED}:{category}:{r['record_id']}")
            built = make(r, rng)
            if built is None:
                continue
            source, text, script = built
            expected = frozenset(owners.get(name_key(source), set()) | {r["record_id"]})
            queries.append(Query(category, text, expected, r["entity_type"], script))
            made += 1

    def exact_alias(r, rng):
        return (a := rng.choice(r["aliases"]), a, "") if r["aliases"] else None

    def altered(change):
        def make(r, rng):
            text = change(r["primary_name"], rng)
            # an alteration that happens to be another published name is not a fair test
            if text is None or name_key(text) in owners:
                return None
            return r["primary_name"], text, ""
        return make

    def cross_script(r, rng):
        if not r["original_script_names"]:
            return None
        original = rng.choice(r["original_script_names"])
        scripts = sorted(scripts_of({"original_script_names": [original]}))
        return (original, original, scripts[0]) if scripts else None

    add("exact_primary", lambda r, rng: (r["primary_name"], r["primary_name"], ""), ordered)
    add("exact_alias", exact_alias, ordered)
    add("typo", altered(_typo), ordered)
    add("word_order", altered(_word_order), ordered)
    add("spelling", altered(_spelling), ordered)
    add("missing_word", altered(_missing_word), ordered)
    add("cross_script", cross_script, ordered)
    return queries


def _recall(ranks: list[int | None]) -> dict:
    return {"n": len(ranks), **{f"recall@{k}": round(sum(r is not None and r <= k for r in ranks) / len(ranks), 4)
                                for k in CUTOFFS}}


def evaluate(client: QdrantClient, records: list[dict], embedder: CachedEmbedder,
             per_category: int = PER_CATEGORY, log=print) -> dict:
    queries = build_queries(records, per_category)
    vectors = embedder.embed([search.query_text(q.text) for q in queries])
    ranks: dict = {m: defaultdict(list) for m in search.MODES}
    by_type: dict = {m: defaultdict(list) for m in search.MODES}
    by_script: dict = {m: defaultdict(list) for m in search.MODES}
    correct_scores: list[float] = []
    missed: dict[str, list] = defaultdict(list)

    for number, (q, vector) in enumerate(zip(queries, vectors), start=1):
        hidden = ("original_script", "profile") if q.category == "cross_script" else ()
        for mode in search.MODES:
            found = search.search(client, mode, q.text, vector, exclude_kinds=hidden)
            rank = next((i for i, c in enumerate(found, 1) if c.record_id in q.expected), None)
            ranks[mode][q.category].append(rank)
            if q.category != "cross_script":
                by_type[mode][q.entity_type].append(rank)
            else:
                by_script[mode][q.script].append(rank)
            if mode == "dense" and rank == 1 and q.category in ("typo", "spelling", "cross_script"):
                correct_scores.append(found[0].score)
            if mode == "hybrid" and rank is None and len(missed[q.category]) < 5:
                missed[q.category].append({"query": q.text, "expected": sorted(q.expected)[:3],
                                           "got": [c.name for c in found[:3]]})
        if number % 500 == 0:
            log(f"evaluated {number}/{len(queries)}")

    unrelated = []
    for text, vector in zip(UNRELATED, embedder.embed([search.query_text(t) for t in UNRELATED])):
        top = search.search(client, "dense", text, vector, limit=1)[0]
        unrelated.append({"query": text, "nearest": top.name, "dense_score": round(top.score, 3)})

    def table(data: dict) -> dict:
        return {mode: {key: _recall(values) for key, values in sorted(groups.items())} for mode, groups in data.items()}

    correct_scores.sort()
    return {
        "queries": len(queries),
        "overall": {m: _recall([r for values in ranks[m].values() for r in values]) for m in search.MODES},
        "by_category": table(ranks), "by_entity_type": table(by_type), "by_script": table(by_script),
        "hybrid_misses": missed,
        "score_overlap": {
            "correct_top1_dense_score_p10": round(correct_scores[len(correct_scores) // 10], 3) if correct_scores else None,
            "correct_top1_dense_score_median": round(correct_scores[len(correct_scores) // 2], 3) if correct_scores else None,
            "unrelated_names": sorted(unrelated, key=lambda u: -u["dense_score"]),
        },
    }
