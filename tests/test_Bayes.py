import pytest

from BeliefNPC.bayes import BayesianNetwork, Node, networkFromJSON, reportLikelihood


def rainNetwork():
    """rain -> wet grass. Small enough to check by hand."""
    return networkFromJSON({"nodes": [
        {"id": "rain", "prior": 0.2},
        {"id": "wet", "parents": ["rain"], "cpt": {"T": 0.9, "F": 0.1}},
    ]})


def test_prior_with_no_evidence():
    assert rainNetwork().query("rain") == pytest.approx(0.2)


def test_posterior_matches_hand_calculation():
    # P(rain | wet) = 0.2*0.9 / (0.2*0.9 + 0.8*0.1) = 0.18 / 0.26
    assert rainNetwork().query("rain", {"wet": True}) == pytest.approx(0.18 / 0.26)


def test_fully_trusted_report_equals_seeing_it():
    net = rainNetwork()
    seen = net.query("rain", {"wet": True})
    told = net.query("rain", softEvidence=[("wet", *reportLikelihood(True, 1.0))])
    assert told == pytest.approx(seen)


def test_coin_flip_report_changes_nothing():
    net = rainNetwork()
    told = net.query("rain", softEvidence=[("wet", *reportLikelihood(True, 0.5))])
    assert told == pytest.approx(0.2)


def test_explaining_away():
    # Two causes of one effect: learning one cause is true makes the other less likely.
    net = networkFromJSON({"nodes": [
        {"id": "a", "prior": 0.3},
        {"id": "b", "prior": 0.3},
        {"id": "lamp", "parents": ["a", "b"], "cpt": {"TT": 0.99, "TF": 0.9, "FT": 0.9, "FF": 0.05}},
    ]})
    onlyLamp = net.query("b", {"lamp": True})
    lampAndA = net.query("b", {"lamp": True, "a": True})
    assert lampAndA < onlyLamp


def test_rejects_cycle():
    with pytest.raises(ValueError):
        BayesianNetwork([
            Node("a", ["b"], {(True,): 0.5, (False,): 0.5}),
            Node("b", ["a"], {(True,): 0.5, (False,): 0.5}),
        ])


def test_rejects_missing_cpt_row():
    with pytest.raises(ValueError):
        networkFromJSON({"nodes": [
            {"id": "a", "prior": 0.5},
            {"id": "b", "parents": ["a"], "cpt": {"T": 0.9}},
        ]})


def test_rejects_impossible_evidence():
    net = networkFromJSON({"nodes": [
        {"id": "a", "prior": 0.5},
        {"id": "b", "parents": ["a"], "cpt": {"T": 1.0, "F": 0.0}},
    ]})
    with pytest.raises(ValueError):
        net.posteriors({"a": False, "b": True})