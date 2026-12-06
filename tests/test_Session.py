from collections import deque

import pytest

from BeliefNPC.beliefs import Belief, BeliefState
from BeliefNPC.retrieval import FactRetriever, TfidfEmbedder
from BeliefNPC.session import GameSession, _infer_claimed_truth_value, classify_speech_act
from BeliefNPC.world import Fact, Location, NPC, Unlock, World


def build_test_world():
    facts = {
        "clue_a": Fact(
            "clue_a",
            "A notched key was found in the snow by the stables.",
            "key",
            "found_at",
            "stables",
            True,
            ["clue"],
        ),
        "secret_b": Fact(
            "secret_b",
            "The hidden ledger is buried under the floorboards.",
            "ledger",
            "hidden_at",
            "floorboards",
            True,
            ["secret", "crime"],
        ),
    }
    locations = {
        "hall": Location("hall", "Great Hall", "Main hall.", ["study"]),
        "study": Location("study", "Study", "Private study.", ["hall"]),
    }
    npc = NPC(
        npcId="clerk",
        name="Thomas",
        role="clerk",
        location="study",
        persona="Cautious clerk.",
        beliefs=BeliefState([
            Belief("clue_a", 0.9, "witnessed"),
            Belief("secret_b", 1.0, "witnessed"),
        ]),
        secrets=["secret_b"],
        coverStory={"secret_b": False},
        unlocks=[
            Unlock(required=["clue_a"], reveals=["secret_b"], minRequired=1),
        ],
        initialTrust=0.5,
    )
    return World(
        worldID="test_world",
        title="Test World",
        premise="Test premise.",
        playerStart="hall",
        locations=locations,
        facts=facts,
        NPCs={"clerk": npc},
        socialGraph=[],
        solution={"culprit": "clerk", "culpritFact": "secret_b", "keyEvidence": ["clue_a"]},
    )


def make_session():
    world = build_test_world()
    retriever = FactRetriever(world.facts, embedder=TfidfEmbedder(), threshold=0.1)
    return GameSession(world=world, retriever=retriever)


def _walk_to(session: GameSession, target_location: str) -> None:
    queue = deque([(session.current_location_id, [])])
    visited = {session.current_location_id}
    while queue:
        loc_id, path = queue.popleft()
        if loc_id == target_location:
            for step in path:
                session.move(step)
            return
        for nxt in session.world.locations[loc_id].connections:
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))
    raise AssertionError(f"No path from {session.current_location_id} to {target_location}")


def test_classify_speech_act():
    assert classify_speech_act("Was a notched key found by the stables?") == "question"
    assert classify_speech_act("Who hid the ledger") == "question"
    assert classify_speech_act("A notched key was found by the stables.") == "assertion"


def test_move_and_talk_to_npc():
    session = make_session()
    with pytest.raises(ValueError):
        session.talk_to("clerk")

    session.move("study")
    npc = session.talk_to("clerk")
    assert npc.npcId == "clerk"
    assert session.active_npc_id == "clerk"

    session.move("hall")
    assert session.active_npc_id is None


def test_question_does_not_mutate_beliefs_or_trust():
    session = make_session()
    session.move("study")
    session.talk_to("clerk")

    before_p = session.world.NPCs["clerk"].beliefs.probability("clue_a")
    before_trust = session.trust_by_npc["clerk"]

    rec = session.step("Was a notched key found in the snow by the stables?")
    assert rec.speech_act == "question"
    assert rec.belief_deltas == {}
    assert rec.trust_after == pytest.approx(before_trust)
    assert session.world.NPCs["clerk"].beliefs.probability("clue_a") == pytest.approx(before_p)


def test_assertion_updates_beliefs_and_trust():
    session = make_session()
    session.move("study")
    session.talk_to("clerk")

    # Contradicting a witnessed true belief lowers trust.
    rec = session.step("A notched key was NOT found in the snow by the stables.")
    assert rec.speech_act == "assertion"
    assert rec.trust_after < rec.trust_before
    assert "clue_a" in rec.belief_deltas


def test_unlock_reveals_secret_once_clue_is_learned_and_mentioned():
    session = make_session()
    session.discover_fact("clue_a")
    session.move("study")
    session.talk_to("clerk")

    assert "secret_b" in session.active_secrets_for(session.world.NPCs["clerk"])

    rec = session.step("A notched key was found in the snow by the stables.")
    assert "secret_b" in rec.newly_unlocked
    assert "secret_b" not in session.active_secrets_for(session.world.NPCs["clerk"])


def test_mentioning_an_unlearned_clue_does_not_unlock():
    session = make_session()
    session.move("study")
    session.talk_to("clerk")

    rec = session.step("A notched key was found in the snow by the stables.")
    assert rec.newly_unlocked == []
    assert "secret_b" in session.active_secrets_for(session.world.NPCs["clerk"])


def test_negation_parsing_with_punctuation_and_contractions():
    assert _infer_claimed_truth_value("Micah was in the study.") is True
    assert _infer_claimed_truth_value("Micah wasn't in the study.") is False
    assert _infer_claimed_truth_value("That's a lie.") is False
    assert _infer_claimed_truth_value("You're wrong!") is False
    assert _infer_claimed_truth_value("It is not false.") is True


def test_follow_up_question_on_reveal_triggers_unlock():
    session = make_session()
    session.discover_fact("clue_a")
    session.move("study")
    session.talk_to("clerk")

    # Player asks directly about the revealed secret after already knowing clue_a
    rec = session.step("Is the hidden ledger buried under the floorboards?")
    assert "secret_b" in rec.newly_unlocked
    assert "secret_b" not in session.active_secrets_for(session.world.NPCs["clerk"])


def test_accuse_evaluates_culprit_and_key_evidence():
    session = make_session()
    wrong = session.accuse("clerk")
    assert wrong["culprit_correct"] is True
    assert wrong["solved"] is False

    session.discover_fact("clue_a")
    right = session.accuse("clerk")
    assert right["solved"] is True
    assert right["evidence_recall"] == 1.0


def test_hollow_pine_end_to_end_investigation_chain():
    session = GameSession.from_world_file("worlds/hollowPine.json", retrieval_threshold=0.2)

    # 1. Move to guest_wing and talk to Sadie to learn Jack found a key
    _walk_to(session, "guest_wing")
    session.talk_to("sadie")
    r1 = session.step("Did Jack find an iron key?")
    assert r1.decision.matched_fact_id == "jack_found_key"
    assert "jack_found_key" in session.known_player_facts

    # 2. Walk to stables, talk to Jack, and unlock found_key_notched
    _walk_to(session, "stables")
    session.talk_to("jack")
    r2 = session.step("Did you find an iron key in the snow?")
    assert "found_key_notched" in r2.newly_unlocked

    # 3. Follow up with Jack to obtain found_key_notched
    r3 = session.step("Does the key you found have a notch filed into it?")
    assert "found_key_notched" in session.known_player_facts