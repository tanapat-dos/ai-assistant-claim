"""Step 2: embed guidance, reuse by content hash, and keep indexes isolated."""

from __future__ import annotations

from app.models import GuidanceSnippet
from app.retrieval import GuidanceIndexCache, content_hash, embed_guidance

from conftest import RecordingEmbedder, make_snippet


def test_identical_guidance_reuses_the_cached_index() -> None:
    snippets = [make_snippet("DOC-1", "Repair guidance", "Use an approved shop.")]
    cache = GuidanceIndexCache(RecordingEmbedder())

    first = embed_guidance(snippets, cache)
    passage_calls = cache.embedder.embed_passages_calls
    second = embed_guidance(list(snippets), cache)

    assert content_hash(snippets) == first.content_hash == second.content_hash
    assert second is first
    assert cache.embedder.embed_passages_calls == passage_calls


def test_knowledge_bases_stay_isolated() -> None:
    cache = GuidanceIndexCache(RecordingEmbedder())
    repair = embed_guidance(
        [make_snippet("DOC-A", "Repair guidance", "Approved repair shops.")], cache
    )
    rental = embed_guidance(
        [make_snippet("DOC-B", "Rental reimbursement", "Check rental limits.")], cache
    )

    assert repair is not rental
    assert repair.search("Which repair shop can I use?")[0].snippet.doc_id == "DOC-A"
    assert rental.search("Please reimburse the rental car")[0].snippet.doc_id == "DOC-B"


def test_search_returns_the_closest_guidance_first() -> None:
    embedder = RecordingEmbedder(
        vectors={
            "Repair guidance. Body A.": [1.0, 0.0, 0.0, 0.0],
            "Rental reimbursement. Body B.": [0.0, 1.0, 0.0, 0.0],
            "Which shop should I use?": [1.0, 0.05, 0.0, 0.0],
        }
    )
    index = embed_guidance(
        [
            GuidanceSnippet(doc_id="DOC-A", title="Repair guidance", text="Body A."),
            GuidanceSnippet(doc_id="DOC-B", title="Rental reimbursement", text="Body B."),
        ],
        GuidanceIndexCache(embedder),
    )

    ranked = index.search("Which shop should I use?", top_k=2)

    assert [match.snippet.doc_id for match in ranked] == ["DOC-A", "DOC-B"]
    assert ranked[0].score > ranked[1].score
