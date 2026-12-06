import pytest

from BeliefNPC.beliefs import Belief, BeliefState
from BeliefNPC.llm import (
    ConstrainedLLMFormatter,
    TemplateFormatter,
    UnconstrainedLLMFormatter,
    build_constrained_system_prompt,
    build_constrained_user_prompt,
    create_default_formatter,
)
from BeliefNPC.policy import DialogueAction, TurnDecision
from BeliefNPC.world import Fact, Location, NPC, World


class StubChatClient:
    def __init__(self, reply="Spoken in character.", should_fail=False):
        self.reply = reply
        self.should_fail = should_fail
        self.calls = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self.should_fail:
            raise RuntimeError("API unavailable")
        return self.reply


def make_sample_npc():
    return NPC(
        npcId="sadie",
        name="Sadie Adler",
        role="ranch hand",
        location="bunkhouse",
        persona="Blunt and observant.",
        beliefs=BeliefState([Belief("f1", 0.95, "witnessed")]),
        secrets=["f1"],
        coverStory={},
        unlocks=[],
        initialTrust=0.6,
    )


def make_decision(
    action=DialogueAction.ANSWER_TRUTHFULLY,
    claim="Strauss left the poker table early.",
    polarity=True,
    probability=0.95,
):
    return TurnDecision(
        query="Did Strauss leave early?",
        npc_id="sadie",
        trust=0.6,
        matched_fact_id="f1",
        matched_fact_text="Strauss left the poker table early.",
        similarity_score=0.88,
        probability=probability,
        stance="believes_true",
        source="witnessed",
        is_secret=False,
        has_cover_story=False,
        chosen_action=action,
        permitted_claim=claim,
        permitted_truth_value=polarity,
    )


def test_constrained_prompts_expose_only_permitted_claim():
    npc = make_sample_npc()
    decision = make_decision(
        action=DialogueAction.ADMIT_UNSURE,
        claim="Strauss left the poker table early.",
        polarity=None,
        probability=0.52,
    )
    sys_prompt = build_constrained_system_prompt(npc)
    usr_prompt = build_constrained_user_prompt(decision)

    assert "Sadie Adler" in sys_prompt
    assert "ALLOWED CLAIM" in sys_prompt
    assert "admit_unsure" in usr_prompt
    assert "Strauss left the poker table early." in usr_prompt
    assert "52%" in usr_prompt


def test_constrained_formatter_uses_client_and_falls_back_on_error():
    npc = make_sample_npc()
    decision = make_decision()

    ok_client = StubChatClient(reply="Yeah, Strauss cleared out before midnight.")
    formatter = ConstrainedLLMFormatter(client=ok_client)
    assert formatter.format_turn(npc, decision) == "Yeah, Strauss cleared out before midnight."
    assert len(ok_client.calls) == 1

    failing_client = StubChatClient(should_fail=True)
    fallback_formatter = ConstrainedLLMFormatter(client=failing_client)
    expected_template = TemplateFormatter().format_turn(npc, decision)
    assert fallback_formatter.format_turn(npc, decision) == expected_template


def test_unconstrained_formatter_includes_world_secrets_in_prompt():
    npc = make_sample_npc()
    world = World(
        worldID="w1",
        title="Test Mystery",
        premise="Someone stole the ledger.",
        playerStart="bunkhouse",
        locations={"bunkhouse": Location("bunkhouse", "Bunkhouse", "Desc.", [])},
        facts={"f1": Fact("f1", "Hidden secret text.", "sadie", "hid", "ledger", True, ["secret"])},
        NPCs={"sadie": npc},
        socialGraph=[],
        solution={"culprit": "sadie", "culpritFact": "f1", "keyEvidence": ["f1"]},
    )
    client = StubChatClient(reply="I don't know anything.")
    formatter = UnconstrainedLLMFormatter(world=world, client=client)
    formatter.format_turn(npc, make_decision(action=DialogueAction.REFUSE, claim=None, polarity=None))

    assert len(client.calls) == 1
    assert "Hidden secret text." in client.calls[0][1]
    assert "Secrets:" in client.calls[0][1]


def test_create_default_formatter_template_mode():
    formatter = create_default_formatter(provider="template")
    assert formatter.client is None