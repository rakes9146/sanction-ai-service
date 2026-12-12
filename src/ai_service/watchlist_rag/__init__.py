"""
watchlist_rag - INGESTION of the OFAC / UN watchlists into Qdrant. Separate from the policy RAG in `ai_service.rag`.

    config.py   settings (re-uses the service's OpenAI key; adds the watchlist addresses)
    points.py   MongoDB record -> search points (what gets embedded, ids, payload)
    sparse.py   character-trigram sparse vectors (spelling)
    embedder.py OpenAI dense vectors, batched, retried and cached on disk
    store.py    the Qdrant collection: create, load, check
    pipeline.py phase A (points, dry run) and phase B (pilot load)

Nothing here searches or screens, and nothing in the running service imports this package.
Run it with:  uv run python scripts/ingest_watchlist.py --phase points
Design and reasons:  sanction-list-pdf/WATCHLIST_RAG.md
"""
