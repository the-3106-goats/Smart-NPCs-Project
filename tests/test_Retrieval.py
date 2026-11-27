import pytest

from BeliefNPC.retrieval import FactRetriever, TfidfEmbedder, cosineSimilarity
from BeliefNPC.world import loadWorldFromFile

WORLD_PATH = "worlds/hollowPine.json"


def test_cosine_similarity_identical_and_orthogonal():
    assert cosineSimilarity([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert cosineSimilarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosineSimilarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_matches_relevant_fact_in_hollow_pine():
    world = loadWorldFromFile(WORLD_PATH)
    retriever = FactRetriever(world.facts, embedder=TfidfEmbedder(), threshold=0.2)

    match = retriever.matchFact("Did Strauss leave the poker table with a headache?")
    assert match is not None
    assert match.fact.factID == "strauss_left_poker_early"


def test_returns_none_below_threshold():
    world = loadWorldFromFile(WORLD_PATH)
    retriever = FactRetriever(world.facts, embedder=TfidfEmbedder(), threshold=0.5)

    assert retriever.matchFact("What is the weather on Mars?") is None


def test_empty_query_returns_no_matches():
    world = loadWorldFromFile(WORLD_PATH)
    retriever = FactRetriever(world.facts)
    assert retriever.retrieve("") == []
    assert retriever.matchFact("   ") is None


def test_top_k_ordering():
    world = loadWorldFromFile(WORLD_PATH)
    retriever = FactRetriever(world.facts, threshold=0.05)
    matches = retriever.retrieve("safe key notch stables", topK=3)
    assert 1 <= len(matches) <= 3
    scores = [m.score for m in matches]
    assert scores == sorted(scores, reverse=True)