"""Watchlist ingestion: points, sparse vectors, cache and Qdrant loading. No network: fake embedder, in-memory Qdrant."""
from qdrant_client import QdrantClient

from ai_service.watchlist_rag import evaluate, pipeline, release, search, store
from ai_service.watchlist_rag.embedder import CachedEmbedder
from ai_service.watchlist_rag.points import points_of
from ai_service.watchlist_rag.sparse import name_key, sparse_vector, trigrams


def record(record_id="OFAC_1", kind="INDIVIDUAL", **changes):
    base = {
        "record_id": record_id, "entity_type": kind, "source": record_id.split("_")[0], "list_version": "OFAC-2026-01-01",
        "primary_name": "Abu ABBAS", "aliases": ["Muhammad ZAYDAN", "ABU abbas"], "weak_aliases": ["Abu"],
        "original_script_names": ["أبو عباس"], "countries": ["PS"],
        "sanction_programs": ["SDGT"], "embedding_text": "Abu ABBAS is an individual.",
    }
    base.update(changes)
    base["name_keys"] = [name_key(n) for n in [base["primary_name"], *base["aliases"], *base["weak_aliases"],
                                               *base["original_script_names"]]]
    return base


def fake_sender(calls):
    def send(texts):
        calls.append(list(texts))
        return [[float(len(t)), 1.0, 0.0, 0.5] for t in texts]
    return send


def test_points_per_name_without_repeats():
    points = points_of(record())
    assert [p.name_kind for p in points] == ["primary", "alias", "weak_alias", "original_script", "profile"]
    assert points[0].text == "abu abbas" and points[0].name == "Abu ABBAS"
    assert points[-1].text == "Abu ABBAS is an individual."
    assert [p.point_id for p in points] == [p.point_id for p in points_of(record())]
    assert points_of(record("OFAC_2"))[0].point_id != points[0].point_id


def test_trigrams_and_sparse_vector():
    assert trigrams("Zaydan") == ["#za", "zay", "ayd", "yda", "dan", "an#"]
    indices, values = sparse_vector("ana ana")
    assert indices == sorted(indices) and set(values) == {2.0}
    assert sparse_vector("---") == ([], [])


def test_cache_sends_each_text_once(tmp_path):
    calls = []
    embedder = CachedEmbedder(fake_sender(calls), "m", 4, tmp_path / "c.sqlite", batch_size=2)
    first = embedder.embed(["a", "bb", "a", "ccc"])
    embedder.close()
    assert [len(c) for c in calls] == [2, 1] and first[0] == first[2]
    again = CachedEmbedder(fake_sender(calls), "m", 4, tmp_path / "c.sqlite")
    assert again.embed(["a", "bb", "a", "ccc"]) == first
    again.close()
    assert again.sent == 0 and len(calls) == 2


def test_load_check_and_remove_stale(tmp_path):
    client = QdrantClient(":memory:")
    assert store.ensure_collection(client, "t", 4) is True
    assert store.ensure_collection(client, "t", 4) is False
    points = points_of(record())
    embedder = CachedEmbedder(fake_sender([]), "m", 4, tmp_path / "c.sqlite")
    structs = [store.to_struct(p, v, embedder.name) for p, v in zip(points, embedder.embed([p.text for p in points]))]
    embedder.close()
    assert "trigram" not in structs[-1].vector                      # profile: dense only
    assert store.load(client, "t", structs) == 0
    assert not any(store.check(client, "t", structs).values())
    assert store.load(client, "t", structs[:-1]) == 1               # a name that disappeared is removed
    assert client.count("t").count == len(structs) - 1


def test_report_and_pilot_selection():
    records = [record(f"OFAC_{i}") for i in range(30)] + [record(f"UN_X{i}", "ORGANISATION") for i in range(10)]
    _, summary, problems = pipeline.build_report(records)
    assert not problems and summary["points"] == 40 * 5
    quota = {"INDIVIDUAL": 5, "ORGANISATION": 3, "VESSEL": 0, "AIRCRAFT": 0}
    chosen = pipeline.select_pilot(records, quota)
    assert len(chosen) == 8
    assert chosen == pipeline.select_pilot(list(reversed(records)), quota)


def test_versions_release_update_and_rollback(tmp_path):
    client = QdrantClient(":memory:")
    embedder = CachedEmbedder(fake_sender([]), "m", 4, tmp_path / "c.sqlite")
    records = [record(f"OFAC_{i}", primary_name=f"Person Number{i}", aliases=[f"Other Name{i}"], weak_aliases=[],
                      original_script_names=[], embedding_text=f"Person {i}.") for i in range(12)]
    points = pipeline.build_report(records)[0]
    quiet = lambda message: None

    first = release.build(client, points, embedder, 4, log=quiet)
    assert first["changed"] and first["collection"] == "watchlist_v1" and first["texts_sent_to_api"] == len(points)
    assert release.live_collection(client) is None
    assert release.build(client, points, embedder, 4, log=quiet)["collection"] == "watchlist_v1"   # resumes
    release.switch_alias(client, "watchlist_v1")

    same = release.build(client, points, embedder, 4, log=quiet)
    assert not same["changed"] and same["texts_sent_to_api"] == 0

    fewer = pipeline.build_report(records[:-1])[0]                       # one record delisted
    sent = embedder.sent
    second = release.build(client, fewer, embedder, 4, log=quiet)
    assert second["collection"] == "watchlist_v2" and embedder.sent == sent
    assert release.switch_alias(client, "watchlist_v2") == "watchlist_v1"
    assert client.count("watchlist_v1").count == len(points) and client.count("watchlist").count == len(fewer)

    try:
        release.build(client, fewer[:5], embedder, 4, log=quiet)
    except ValueError as exc:
        assert "10% fewer" in str(exc)
    else:
        raise AssertionError("a much smaller load was accepted")

    found = search.search(client, "sparse", "Person Number3")
    assert found[0].record_id == "OFAC_3" and len({c.record_id for c in found}) == len(found)
    release.switch_alias(client, "watchlist_v1")
    assert release.live_collection(client) == "watchlist_v1"
    embedder.close()


def test_generated_queries():
    records = [record(f"OFAC_{i}", primary_name=f"Yousef Mohammed Number{chr(97 + i)}") for i in range(5)]
    queries = evaluate.build_queries(records, per_category=3)
    assert {q.category for q in queries} >= {"exact_primary", "typo", "word_order", "spelling", "cross_script"}
    assert queries == evaluate.build_queries(records, per_category=3)
    assert all(q.expected for q in queries)
