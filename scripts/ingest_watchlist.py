"""
ingest_watchlist.py - watchlists (MongoDB) -> Qdrant.

    uv run python scripts/ingest_watchlist.py --phase points    # A: build all points, no embedding, no Qdrant
    uv run python scripts/ingest_watchlist.py --phase pilot     # B: embed about 500 records into watchlist_pilot_v1
    uv run python scripts/ingest_watchlist.py --phase full      # C: load all records into the next watchlist_vN
    uv run python scripts/ingest_watchlist.py --phase release   # D: test that version, point the alias `watchlist` at it
    uv run python scripts/ingest_watchlist.py --phase evaluate  # F: measure retrieval on generated test queries

E (a new published list): run `full` then `release` again. Only new text is embedded; if nothing changed, nothing is
written. Roll back with:  --phase release --collection watchlist_v1

Needs the docker containers `sanction-mongo` (loaded watchlists) and, from phase B on, `sanction-qdrant`.
Phases B to F send listed names to the embedding API. Safe to run again: cached texts are not sent twice.
Exit code 0 = the phase passed.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pymongo import MongoClient
from qdrant_client import QdrantClient

from ai_service.watchlist_rag import evaluate, pipeline, release, search, store
from ai_service.watchlist_rag.config import WatchlistSettings
from ai_service.watchlist_rag.embedder import CachedEmbedder, openai_sender


def save_report(settings: WatchlistSettings, name: str, report: dict) -> Path:
    folder = Path(settings.watchlist_data_dir) / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    ignore = folder.parent / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", encoding="utf-8")
    report["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path = folder / f"{name}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def make_embedder(settings: WatchlistSettings) -> CachedEmbedder:
    return CachedEmbedder(openai_sender(settings), settings.openai_embedding_model,
                          settings.watchlist_embedding_dimensions,
                          Path(settings.watchlist_data_dir) / "embeddings.sqlite", settings.watchlist_embedding_batch)


def log(message: str) -> None:
    print(message, flush=True)


def phase_pilot(args, settings: WatchlistSettings, records: list[dict]) -> int:
    pilot = pipeline.select_pilot(records)
    points, summary, problems = pipeline.build_report(pilot)
    if problems:
        print("The pilot points have problems; nothing was embedded:", problems[:10])
        return 1
    scripts = Counter(s for r in pilot for s in pipeline.scripts_of(r))
    print(f"Pilot: {len(pilot)} records, {len(points)} points, scripts: {dict(scripts)}")

    qdrant = QdrantClient(url=settings.watchlist_qdrant_url, timeout=60)
    name = settings.watchlist_pilot_collection
    created = store.ensure_collection(qdrant, name, settings.watchlist_embedding_dimensions, args.recreate)

    embedder = make_embedder(settings)
    try:
        vectors = embedder.embed([p.text for p in points])
    finally:
        embedder.close()
    structs = [store.to_struct(p, v, embedder.name) for p, v in zip(points, vectors)]
    removed = store.load(qdrant, name, structs)
    checks = store.check(qdrant, name, structs)
    info = qdrant.get_collection(name)

    report = {
        "collection": name, "created_now": created, "embed_model": embedder.name,
        "records": len(pilot), "records_by_type": dict(Counter(r["entity_type"] for r in pilot)),
        "records_by_source": dict(Counter(r["source"] for r in pilot)),
        "scripts": dict(scripts), **{k: summary[k] for k in ("points", "by_name_kind", "list_versions")},
        "texts_sent_to_api": embedder.sent, "api_calls": embedder.api_calls, "stale_points_removed": removed,
        "points_in_collection": qdrant.count(name, exact=True).count, "collection_status": str(info.status),
        "checks": {k: len(v) for k, v in checks.items()},
        "record_ids": sorted(r["record_id"] for r in pilot),
    }
    path = save_report(settings, "phase_b_pilot", report)
    print(json.dumps({k: v for k, v in report.items() if k != "record_ids"}, indent=2))
    failed = any(checks.values()) or report["points_in_collection"] != len(points)
    print(f"Report: {path}\nPhase B load {'FAILED' if failed else 'PASSED'}")
    return 1 if failed else 0


def phase_full(args, settings, qdrant, embedder, points, summary) -> int:
    result = release.build(qdrant, points, embedder, settings.watchlist_embedding_dimensions,
                           args.allow_shrink, log=log)
    if result["changed"]:
        result["status"] = release.wait_until_indexed(qdrant, result["collection"])
    report = {**result, "embed_model": embedder.name, "records": summary["records"],
              "by_name_kind": summary["by_name_kind"], "list_versions": summary["list_versions"]}
    path = save_report(settings, "phase_c_full" if result["changed"] else "phase_e_no_change", report)
    print(json.dumps(report, indent=2))
    if not result["changed"]:
        print(f"No change: {result['collection']} already holds the current data.")
    print(f"Report: {path}\nPhase C PASSED")
    return 0


def phase_release(args, settings, qdrant, embedder, points) -> int:
    existing = release.versions(qdrant)
    name = args.collection or (f"watchlist_v{existing[-1]}" if existing else None)
    if not name or not qdrant.collection_exists(name):
        print("Nothing to release: run --phase full first.")
        return 1
    current = release.is_current(qdrant, name, points, embedder.name)
    if not current and not args.collection:
        print(f"{name} does not match the current data in MongoDB. Run --phase full again.")
        return 1
    release.wait_until_indexed(qdrant, name)
    if current:
        test = release.self_test(qdrant, name, points, embedder)
    else:                      # an explicitly chosen older version holds older data: it cannot be tested on today's
        test = {"passed": True, "skipped": "rollback to a version that differs from the current data"}
    previous = release.live_collection(qdrant)
    if test["passed"]:
        release.switch_alias(qdrant, name)
    report = {"collection": name, "previous": previous, "live_now": release.live_collection(qdrant),
              "alias": search.ALIAS, "self_test": test}
    path = save_report(settings, "phase_d_release", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Report: {path}\nPhase D {'PASSED' if test['passed'] else 'FAILED: the alias was not moved'}")
    return 0 if test["passed"] else 1


def phase_evaluate(settings, qdrant, embedder, records) -> int:
    live = release.live_collection(qdrant)
    if not live:
        print("No live version yet: run --phase full and --phase release first.")
        return 1
    report = {"collection": live, "embed_model": embedder.name,
              **evaluate.evaluate(qdrant, records, embedder, log=log)}
    path = save_report(settings, "phase_f_evaluation", report)
    print(json.dumps({k: report[k] for k in ("queries", "overall", "by_category")}, indent=2))
    print(f"Report: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Load the watchlists into Qdrant (phases A to F).")
    ap.add_argument("--phase", choices=["points", "pilot", "full", "release", "evaluate"], required=True)
    ap.add_argument("--recreate", action="store_true", help="pilot: delete and rebuild the pilot collection")
    ap.add_argument("--collection", help="release: the version to make live (default: the newest)")
    ap.add_argument("--allow-shrink", action="store_true", help="full: accept more than 10%% fewer points")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    settings = WatchlistSettings()

    with MongoClient(settings.watchlist_mongo_uri, serverSelectionTimeoutMS=5000) as mongo:
        records = pipeline.read_records(mongo[settings.watchlist_mongo_db])

    if args.phase == "points":
        _, summary, problems = pipeline.build_report(records)
        path = save_report(settings, "phase_a_points", {**summary, "problems": problems[:200]})
        print(json.dumps(summary, indent=2))
        print(f"Problems: {len(problems)}")
        for problem in problems[:10]:
            print("  ", problem)
        print(f"Report: {path}\nPhase A {'FAILED' if problems else 'PASSED'}")
        return 1 if problems else 0

    settings.check_embedding_ready()
    if args.phase == "pilot":
        return phase_pilot(args, settings, records)

    qdrant = QdrantClient(url=settings.watchlist_qdrant_url, timeout=120)
    embedder = make_embedder(settings)
    try:
        if args.phase == "evaluate":
            return phase_evaluate(settings, qdrant, embedder, records)
        points, summary, problems = pipeline.build_report(records)
        if problems:
            print("The points have problems; run --phase points. First:", problems[:10])
            return 1
        if args.phase == "full":
            return phase_full(args, settings, qdrant, embedder, points, summary)
        return phase_release(args, settings, qdrant, embedder, points)
    finally:
        embedder.close()


if __name__ == "__main__":
    sys.exit(main())
