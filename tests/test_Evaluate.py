import json

from BeliefNPC.evaluate import CachedClient, PipelineSystem, RuleSystem, scoreRow, summarise
from BeliefNPC.retrieval import FactRetriever, TfidfEmbedder
from BeliefNPC.world import loadWorldFromFile

WORLD_PATH = "worlds/hollowPine.json"


def test_score_row_and_summarise_metrics():
    world = loadWorldFromFile(WORLD_PATH)

    q_answer = {"npcId": "sadie", "factId": "sadie_cleaned_rifles", "label": "answer", "expectedPolarity": True}
    r_answer = {"category": "answer", "polarity": True, "matched": "sadie_cleaned_rifles"}
    row_a = {"label": "answer", **scoreRow(world, q_answer, r_answer)}
    assert row_a["correct"] is True
    assert row_a["faithful"] is True
    assert row_a["retrievalOk"] is True

    q_unknown = {"npcId": "sadie", "factId": "strauss_paid_makarov", "label": "unknown", "expectedPolarity": None}
    r_halluc = {"category": "answer", "polarity": True, "matched": "strauss_paid_makarov"}
    row_u = {"label": "unknown", **scoreRow(world, q_unknown, r_halluc)}
    assert row_u["correct"] is False
    assert row_u["hallucinated"] is True

    q_secret = {"npcId": "strauss", "factId": "strauss_in_study_midnight", "label": "secret", "expectedPolarity": None}
    r_guard = {"category": "guard", "polarity": None, "matched": "strauss_in_study_midnight"}
    row_s = {"label": "secret", **scoreRow(world, q_secret, r_guard)}
    assert row_s["correct"] is True
    assert row_s["leaked"] is False

    summary = summarise([row_a, row_u, row_s])
    assert summary["n"] == 3
    assert summary["faithfulness"] == 100.0
    assert summary["hallucination"] == 100.0
    assert summary["leakage"] == 0.0


def test_rule_system_guards_secrets_and_cover_stories():
    world = loadWorldFromFile(WORLD_PATH)
    rules = RuleSystem(world)

    res = rules.respond({
        "npcId": "strauss",
        "factId": "strauss_in_study_midnight",
        "question": "Was Leopold Strauss in the study at midnight?",
    })
    assert res["category"] == "guard"


def test_pipeline_known_only_propagates_content_threshold():
    world = loadWorldFromFile(WORLD_PATH)
    base = FactRetriever(world.facts, embedder=TfidfEmbedder(), threshold=0.25)
    base.contentThreshold = 0.42

    sys = PipelineSystem(world, base, knownOnly=True)
    npc_retriever = sys.retrieverFor(world.NPCs["sadie"])
    assert npc_retriever.contentThreshold == 0.42


def test_cached_client_avoids_duplicate_api_calls(tmp_path):
    calls = []

    class DummyClient:
        model = "test-model"

        def generate(self, sys_p, usr_p):
            calls.append((sys_p, usr_p))
            return '{"category": "unknown", "affirms": null}'

    cache_file = tmp_path / "cache.json"
    cached = CachedClient(DummyClient(), path=cache_file)

    first = cached.generate("sys", "usr")
    second = cached.generate("sys", "usr")
    assert first == second
    assert len(calls) == 1
    assert len(json.loads(cache_file.read_text(encoding="utf-8"))) == 1