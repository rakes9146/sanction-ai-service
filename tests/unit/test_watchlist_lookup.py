"""The watchlist search the agent uses: information only, and a failed search holds the payment."""
from ai_service.watchlist_rag import lookup
from ai_service.watchlist_rag.lookup import NoWatchlist, make_watchlist, similarity
from ai_service.config import Settings


def test_similarity_ignores_word_order_and_separates_unrelated_names():
    assert similarity("zaydan muhammad", "Muhammad Zaydan") == 1.0
    assert similarity("Ravi Kumar", "Karakum Shipping Co") < 0.80


def test_the_search_is_off_unless_it_is_switched_on_and_configured():
    assert isinstance(make_watchlist(Settings(watchlist_search_enabled=False)), NoWatchlist)
    assert isinstance(make_watchlist(Settings(watchlist_search_enabled=True, openai_api_key="")), NoWatchlist)
    assert lookup.NoWatchlist().similar_names("x") == [] and lookup.NoWatchlist().linked_parties(["a"]) == []
