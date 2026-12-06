import copy
import json

import pytest

from BeliefNPC.beliefs import BELIEVES_TRUE
from BeliefNPC.world import WorldError, buildWorldFromData, loadWorldFromFile

WORLD_PATH = "worlds/hollowPine.json"


@pytest.fixture
def rawWorld():
    """A fresh copy of the JSON for tests that break it on purpose."""
    with open(WORLD_PATH, encoding="utf-8") as file:
        return json.load(file)


def test_world_matches_proposal_size():
    world = loadWorldFromFile(WORLD_PATH)
    assert 6 <= len(world.NPCs) <= 10
    assert 50 <= len(world.facts) <= 100


def test_no_npc_knows_everything():
    world = loadWorldFromFile(WORLD_PATH)
    for npc in world.NPCs.values():
        assert len(npc.beliefs.knownFacts()) < len(world.facts)


def test_sadie_wrongly_blames_micah():
    sadie = loadWorldFromFile(WORLD_PATH).NPCs["sadie"].beliefs
    assert sadie.stance("micah_in_study_midnight") == BELIEVES_TRUE
    assert not loadWorldFromFile(WORLD_PATH).facts["micah_in_study_midnight"].truth


def test_sadie_explaining_away_demo():
    sadie = loadWorldFromFile(WORLD_PATH).NPCs["sadie"].beliefs
    sadie.hear("micah_at_poker_until_one", True, 0.9, "told:player")
    sadie.hear("strauss_left_poker_early", True, 0.9, "told:player")
    assert sadie.probability("strauss_in_study_midnight") > sadie.probability("micah_in_study_midnight")
    assert sadie.stance("strauss_in_study_midnight") == BELIEVES_TRUE


def test_arthur_comes_to_suspect_strauss():
    arthur = loadWorldFromFile(WORLD_PATH).NPCs["arthur"].beliefs
    assert arthur.probability("strauss_killed_dutch") < 0.1
    for clue in ["strauss_dropped_key_at_stables", "strauss_paid_makarov", "strauss_in_study_midnight"]:
        arthur.hear(clue, True, 0.9, "told:player")
    assert arthur.stance("strauss_killed_dutch") == BELIEVES_TRUE


def test_reports_unknown_fact(rawWorld):
    rawWorld["npcs"][0]["beliefs"].append({"factId": "no_such_fact", "probability": 1.0, "source": "witnessed"})
    with pytest.raises(WorldError):
        buildWorldFromData(rawWorld)


def test_reports_one_way_path(rawWorld):
    rawWorld["locations"][1]["connections"] = []
    with pytest.raises(WorldError):
        buildWorldFromData(rawWorld)


def test_reports_secret_npc_does_not_know(rawWorld):
    rawWorld["npcs"][3]["secrets"] = ["strauss_paid_makarov"]  # Sadie doesn't know this
    with pytest.raises(WorldError):
        buildWorldFromData(rawWorld)


def test_lebron_secret_sauce_world_loads_validly():
    world = loadWorldFromFile("worlds/lebronSecretSauce.json")
    assert world.worldID == "lebronSecretSauce"
    assert len(world.NPCs) >= 6
    assert world.solution["culprit"] in world.NPCs


def test_reports_missing_solution(rawWorld):
    rawWorld["solution"] = None
    with pytest.raises(WorldError):
        buildWorldFromData(rawWorld)