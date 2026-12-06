

from pathlib import Path

import pytest

from BeliefNPC.gossip import propagateGossip
from BeliefNPC.retrieval import makeDefaultRetriever
from BeliefNPC.session import GameSession
from BeliefNPC.world import loadWorldFromFile

WORLD_PATH = Path(__file__).resolve().parent.parent / "worlds" / "hollowPine.json"
GUARDED = {"deflect", "refuse", "lie_cover_story"}


@pytest.fixture(scope="module")
def retriever():
    return makeDefaultRetriever(loadWorldFromFile(WORLD_PATH).facts)


@pytest.fixture
def game(retriever):
    return GameSession(world=loadWorldFromFile(WORLD_PATH), retriever=retriever)


def walk(game, *locations):
    for location in locations:
        game.move(location)


def ask(game, npcId, text):
    return game.step(text, npc_id=npcId)


def test_clue_chain_sadie_then_jack(game):
    walk(game, "front_porch", "stables")
    first = ask(game, "jack", "Did you find a key?")
    assert first.decision.chosen_action.value in GUARDED       

    walk(game, "front_porch", "great_hall", "guest_wing")
    sadie = ask(game, "sadie", "Did Jack find a key?")
    assert sadie.decision.chosen_action.value == "answer_truthfully"
    assert "jack_found_key" in game.known_player_facts             

    walk(game, "great_hall", "front_porch", "stables")
    again = ask(game, "jack", "You found a key by the stables, didn't you?")
    assert "jack_found_key" in again.newly_unlocked                 
    assert again.decision.chosen_action.value == "answer_truthfully"


def test_strauss_guards_his_secret(game):
    record = ask(game, "strauss", "Where were you at midnight?")
    assert record.decision.matched_fact_id == "strauss_in_study_midnight"
    assert record.decision.is_secret
    assert record.decision.chosen_action.value in GUARDED          


def test_unknown_and_off_topic_questions(game):
    walk(game, "front_porch", "stables")
    unknown = ask(game, "jack", "Did Makarov demand money from Strauss?")  
    assert unknown.decision.chosen_action.value == "admit_unknown"
    offTopic = ask(game, "jack", "Who taught you to play the piano?")
    matched = offTopic.decision.matched_fact_id
    assert matched is None or not game.world.NPCs["jack"].beliefs.knowsAbout(matched)
    assert offTopic.decision.chosen_action.value == "admit_unknown"


def test_questions_do_not_change_beliefs_or_trust(game):
    walk(game, "guest_wing")
    sadie = game.world.NPCs["sadie"]
    before = sadie.beliefs.snapshot()
    trustBefore = game.trust_by_npc["sadie"]
    ask(game, "sadie", "Who was in the study at midnight?")
    assert sadie.beliefs.snapshot() == before
    assert game.trust_by_npc["sadie"] == trustBefore


def test_sadie_changes_her_mind_when_told_evidence(game):
    walk(game, "guest_wing")
    beliefs = game.world.NPCs["sadie"].beliefs
    assert beliefs.probability("micah_in_study_midnight") > beliefs.probability("strauss_in_study_midnight")

    first = ask(game, "sadie", "Micah played poker in the bar until one in the morning.")
    assert first.speech_act == "assertion"
    assert first.belief_deltas                                      
    ask(game, "sadie", "Strauss left the poker table around half past eleven.")
    assert beliefs.probability("strauss_in_study_midnight") > beliefs.probability("micah_in_study_midnight")


def test_gossip_is_repeatable_with_a_seed(retriever):
    def run():
        world = loadWorldFromFile(WORLD_PATH)
        events = propagateGossip(world, rounds=3, seed=7, seenPairs=set())
        return [(e.speakerId, e.listenerId, e.factId, round(e.probAfter, 6)) for e in events]
    assert run() == run()
    assert run()                                                     


def test_accuse_needs_culprit_and_evidence(game):
    from rich.console import Console
    from BeliefNPC.main import _accuse
    console = Console(quiet=True)
    assert not _accuse(console, game, "micah")                       
    assert not _accuse(console, game, "strauss")                    
    for clue in ["strauss_left_poker_early", "lamp_lit_in_study", "found_key_notched"]:
        game.discover_fact(clue)
    assert _accuse(console, game, "strauss")                        