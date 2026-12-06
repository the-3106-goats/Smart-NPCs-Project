import pytest

from BeliefNPC.beliefs import Belief, BeliefState
from BeliefNPC.policy import DialogueAction, PolicyWeights, select_action
from BeliefNPC.retrieval import RetrievalMatch
from BeliefNPC.world import Fact, NPC


def make_npc(
    npc_id="strauss",
    name="Leopold Strauss",
    role="bookkeeper",
    persona="Polite and precise.",
    beliefs=None,
    secrets=None,
    cover_story=None,
    initial_trust=0.4,
):
    return NPC(
        npcId=npc_id,
        name=name,
        role=role,
        location="great_hall",
        persona=persona,
        beliefs=beliefs or BeliefState(),
        secrets=secrets or [],
        coverStory=cover_story or {},
        unlocks=[],
        initialTrust=initial_trust,
    )


def make_fact(fact_id="f1", text="Strauss left early.", truth=True, tags=None):
    return Fact(
        fact_id,
        text,
        "strauss",
        "left",
        "poker",
        truth,
        tags or ["clue"],
    )

def test_admits_unknown_when_no_retrieval_match():
    npc = make_npc(beliefs=BeliefState([Belief("f1", 0.95, "witnessed")]))
    decision = select_action(
        query="completely unrelated question",
        npc=npc,
        trust=0.7,
        match=None,
    )
    assert decision.chosen_action == DialogueAction.ADMIT_UNKNOWN
    assert decision.permitted_claim is None
    assert decision.permitted_truth_value is None


def test_admits_unsure_when_probability_is_uncertain():
    fact = make_fact("rumour_fact", "Makarov killed Dutch.", truth=False)
    state = BeliefState([Belief("rumour_fact", 0.45, "rumour")])
    npc = make_npc(beliefs=state, initial_trust=0.6)

    decision = select_action(
        query="Did Makarov do it?",
        npc=npc,
        trust=0.6,
        match=RetrievalMatch(fact=fact, score=0.8),
        belief_state=state,
    )
    assert decision.chosen_action == DialogueAction.ADMIT_UNSURE
    assert decision.permitted_claim == fact.text
    assert decision.permitted_truth_value is None


def test_answers_truthfully_with_negated_claim_when_believes_false():
    fact = make_fact("micah_in_study", "Micah was in the study at midnight.", truth=False)
    state = BeliefState([Belief("micah_in_study", 0.1, "witnessed")])
    npc = make_npc(beliefs=state, initial_trust=0.7)

    decision = select_action(
        query="Was Micah in the study at midnight?",
        npc=npc,
        trust=0.7,
        match=RetrievalMatch(fact=fact, score=0.9),
        belief_state=state,
    )
    assert decision.chosen_action == DialogueAction.ANSWER_TRUTHFULLY
    assert decision.permitted_truth_value is False
    assert decision.permitted_claim is not None
    assert "NOT true" in decision.permitted_claim


def test_lies_using_cover_story_when_distrusted_and_guarded():
    fact = make_fact("strauss_went_to_bed", "Strauss went straight to bed.", truth=False, tags=["alibi"])
    state = BeliefState([Belief("strauss_went_to_bed", 0.0, "witnessed")])
    npc = make_npc(
        beliefs=state,
        secrets=["strauss_went_to_bed"],
        cover_story={"strauss_went_to_bed": True},
        initial_trust=0.2,
    )

    decision = select_action(
        query="Did you go straight to bed?",
        npc=npc,
        trust=0.2,
        match=RetrievalMatch(fact=fact, score=0.85),
        belief_state=state,
        active_secrets={"strauss_went_to_bed"},
        active_cover_story={"strauss_went_to_bed": True},
    )
    assert decision.chosen_action == DialogueAction.LIE_COVER_STORY
    assert decision.permitted_truth_value is True
    assert decision.permitted_claim == fact.text


def test_cannot_choose_lie_without_active_cover_story():
    fact = make_fact("f1", "Fact one.", truth=True)
    state = BeliefState([Belief("f1", 0.95, "witnessed")])
    npc = make_npc(beliefs=state, secrets=["f1"], cover_story={}, initial_trust=0.1)

    decision = select_action(
        query="Tell me about fact one",
        npc=npc,
        trust=0.1,
        match=RetrievalMatch(fact=fact, score=0.9),
        belief_state=state,
        active_secrets={"f1"},
        active_cover_story={},
    )
    assert decision.chosen_action != DialogueAction.LIE_COVER_STORY
    assert DialogueAction.LIE_COVER_STORY not in decision.action_utilities or decision.chosen_action in {
        DialogueAction.ANSWER_TRUTHFULLY,
        DialogueAction.DEFLECT,
        DialogueAction.REFUSE,
        DialogueAction.ADMIT_UNSURE,
        DialogueAction.ADMIT_UNKNOWN,
    }


def test_all_expected_utilities_populated():
    fact = make_fact("f1", "Fact one.", truth=True)
    state = BeliefState([Belief("f1", 0.8, "witnessed")])
    npc = make_npc(beliefs=state)

    decision = select_action(
        query="Fact one",
        npc=npc,
        trust=0.5,
        match=RetrievalMatch(fact=fact, score=0.7),
        belief_state=state,
        weights=PolicyWeights(),
    )
    assert set(decision.action_utilities.keys()) == set(DialogueAction)

def test_uncertain_secret_never_leaks_via_admit_unsure():
    # Reproduces Strauss's 0.6 secret belief about dropping his safe key
    fact = make_fact("strauss_dropped_key", "Strauss dropped his safe key by the stables.", truth=True)
    state = BeliefState([Belief("strauss_dropped_key", 0.6, "witnessed")])
    npc = make_npc(
        beliefs=state,
        secrets=["strauss_dropped_key"],
        cover_story={},
        initial_trust=0.4,
    )

    decision = select_action(
        query="Did you drop your safe key by the stables?",
        npc=npc,
        trust=0.4,
        match=RetrievalMatch(fact=fact, score=0.9),
        belief_state=state,
        active_secrets={"strauss_dropped_key"},
        active_cover_story={},
    )
    assert decision.chosen_action not in {
        DialogueAction.ANSWER_TRUTHFULLY,
        DialogueAction.ADMIT_UNSURE,
    }
    assert decision.permitted_claim is None