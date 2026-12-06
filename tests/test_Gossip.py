import pytest

from BeliefNPC.gossip import propagateGossip
from BeliefNPC.world import loadWorldFromFile

WORLD_PATH = "worlds/hollowPine.json"

def test_gossip_is_deterministic_with_seed():
    worldA = loadWorldFromFile(WORLD_PATH)
    worldB = loadWorldFromFile(WORLD_PATH)

    eventsA = propagateGossip(worldA, rounds=2, seed=42)
    eventsB = propagateGossip(worldB, rounds=2, seed=42)

    assert len(eventsA) > 0
    assert [(e.speakerId, e.listenerId, e.factId, e.claimedValue) for e in eventsA] == [
        (e.speakerId, e.listenerId, e.factId, e.claimedValue) for e in eventsB
    ]


def test_speaker_never_leaks_unguarded_secrets():
    world = loadWorldFromFile(WORLD_PATH)
    events = propagateGossip(world, rounds=5, distortionRate=0.0, seed=7)

    for event in events:
        speaker = world.NPCs[event.speakerId]
        if event.factId in speaker.secrets:
            assert event.factId in speaker.coverStory
            assert event.claimedValue == speaker.coverStory[event.factId]


def test_gossip_updates_listener_belief_and_preserves_witnessed():
    world = loadWorldFromFile(WORLD_PATH)
    certainBefore = [
        (npc.npcId, factId, npc.beliefs.probability(factId))
        for npc in world.NPCs.values()
        for factId in npc.beliefs.knownFacts()
        if npc.beliefs.source(factId) == "witnessed"
        and not npc.beliefs.inNetwork(factId)
        and npc.beliefs.probability(factId) in (0.0, 1.0)
    ]

    events = propagateGossip(world, rounds=3, seed=123)
    assert any(e.probBefore is None or e.probAfter != pytest.approx(e.probBefore) for e in events)

    # Witnessed certainty (1.0 or 0.0) should never be overturned by gossip
    for npcId, factId, prob in certainBefore:
        assert world.NPCs[npcId].beliefs.probability(factId) == pytest.approx(prob)
        assert world.NPCs[npcId].beliefs.source(factId) == "witnessed"


def test_zero_closeness_edges_never_fire():
    world = loadWorldFromFile(WORLD_PATH)
    for edge in world.socialGraph:
        edge.closeness = 0.0

    assert propagateGossip(world, rounds=3, seed=1) == []


def test_seen_pairs_prevents_repeat_gossip_compounding():
    world = loadWorldFromFile(WORLD_PATH)
    seen = set()

    first_round = propagateGossip(world, rounds=1, seed=10, seenPairs=seen)
    assert len(first_round) > 0
    first_triples = {(e.speakerId, e.listenerId, e.factId) for e in first_round}
    assert first_triples.issubset(seen)

    second_round = propagateGossip(world, rounds=1, seed=10, seenPairs=seen)
    second_triples = {(e.speakerId, e.listenerId, e.factId) for e in second_round}
    assert first_triples.isdisjoint(second_triples)