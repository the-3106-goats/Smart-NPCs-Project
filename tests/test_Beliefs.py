import pytest

from BeliefNPC.bayes import networkFromJSON
from BeliefNPC.beliefs import (Belief, BeliefState, BELIEVES_TRUE, BELIEVES_FALSE,
                               UNSURE, UNKNOWN)


def test_unknown_is_different_from_unsure():
    state = BeliefState([Belief("coin_flip", 0.5, "rumour")])
    assert state.stance("coin_flip") == UNSURE
    assert state.stance("never_heard_of_it") == UNKNOWN
    assert state.probability("never_heard_of_it") is None


def test_stance_thresholds():
    state = BeliefState([Belief("yes", 0.9, "witnessed"), Belief("no", 0.1, "witnessed")])
    assert state.stance("yes") == BELIEVES_TRUE
    assert state.stance("no") == BELIEVES_FALSE


def test_hearing_uses_bayes_rule():
    state = BeliefState([Belief("x", 0.3, "rumour")])
    newP = state.hear("x", True, 0.8, "told:arthur")
    assert newP == pytest.approx(0.3 * 0.8 / (0.3 * 0.8 + 0.7 * 0.2))
    assert state.source("x") == "told:arthur"


def test_hearing_a_new_fact_starts_from_half():
    state = BeliefState()
    assert state.hear("x", False, 0.7, "told:player") == pytest.approx(0.3)
    assert state.knowsAbout("x")


def test_gossip_cannot_overturn_certainty():
    state = BeliefState([Belief("x", 1.0, "witnessed")])
    assert state.hear("x", False, 0.99, "told:micah") == pytest.approx(1.0)
    assert state.source("x") == "witnessed"


def test_network_updates_connected_beliefs():
    net = networkFromJSON({"nodes": [
        {"id": "cause", "prior": 0.2},
        {"id": "effect", "parents": ["cause"], "cpt": {"T": 0.9, "F": 0.1}},
    ]})
    state = BeliefState(network=net)
    before = state.probability("cause")
    state.hear("effect", True, 0.9, "told:player")
    assert state.probability("cause") > before


def test_fact_cannot_be_in_both_places():
    net = networkFromJSON({"nodes": [{"id": "x", "prior": 0.5}]})
    with pytest.raises(ValueError):
        BeliefState([Belief("x", 0.5, "rumour")], network=net)