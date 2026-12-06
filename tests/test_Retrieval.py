import pytest

from BeliefNPC.retrieval import FactRetriever, TfidfEmbedder, cosineSimilarity
from BeliefNPC.world import loadWorldFromFile
from BeliefNPC.retrieval import removePronouns, resolvePronouns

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


def test_pronoun_helpers_strip_listener_phrases():
    q = "Do you know whether you left your rifle in the bunkhouse?"
    resolved = resolvePronouns(q, "Sadie")
    stripped = removePronouns(q)

    assert "Sadie" in resolved
    assert "do you know" not in resolved.lower()
    assert "you" not in stripped.lower()


def test_lemma_normalization_matches_verb_tense_shifts():
    world = loadWorldFromFile(WORLD_PATH)
    retriever = FactRetriever(world.facts, embedder=TfidfEmbedder(), threshold=0.2)

    match = retriever.matchFact("Did Jack find an iron key in the snow?")
    assert match is not None
    assert match.fact.factID == "jack_found_key"


def test_short_name_fallback_when_name_absent_from_facts():
    lebron_world = loadWorldFromFile("worlds/lebronSecretSauce.json")
    retriever = FactRetriever(lebron_world.facts, embedder=TfidfEmbedder(), threshold=0.2)

    # Neither "Mike" nor "Mancias" appears in facts (referenced as "head trainer"),
    # so shortNameFor must not return a partial single-token guess like "Mike".
    assert retriever.shortNameFor("Mike Mancias") == "Mike Mancias"