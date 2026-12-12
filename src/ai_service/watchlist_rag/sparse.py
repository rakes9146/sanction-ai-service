"""
sparse.py - character trigrams as a Qdrant sparse vector. No AI model involved.

"zaydan" -> #za, zay, ayd, yda, dan, an#        ('#' marks the start and end of a word)

Each trigram becomes a number (its CRC32) and the value is how often it occurs. Qdrant applies IDF weighting at query
time (the collection is created with that modifier), so rare trigrams count more than common ones.
The query side must use the same two functions.
"""
from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter

_APOSTROPHES = "['`‘’ʼʻʾʿ´]"


def name_key(name: str) -> str:
    """No accents, case or punctuation; word order kept.

    MUST stay identical to `name_key` in sanction-list-pdf/build_typed_watchlists.py, which wrote `name_keys` in
    MongoDB. Phase A checks this against the stored values.
    """
    decomposed = unicodedata.normalize("NFKD", name)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    folded = unicodedata.normalize("NFC", stripped).casefold()
    folded = re.sub(_APOSTROPHES, "", folded)
    return " ".join(re.sub(r"[\W_]+", " ", folded).split())


def trigrams(name: str) -> list[str]:
    grams: list[str] = []
    for word in name_key(name).split():
        padded = f"#{word}#"
        grams += [padded[i:i + 3] for i in range(len(padded) - 2)]
    return grams


def sparse_vector(name: str) -> tuple[list[int], list[float]]:
    """(indices, values) sorted by index. Empty lists if the name has no letters or digits."""
    counts: Counter[int] = Counter(zlib.crc32(g.encode("utf-8")) for g in trigrams(name))
    indices = sorted(counts)
    return indices, [float(counts[i]) for i in indices]
