"""Game session state, clue unlocks, trust updates, and turn orchestration."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from BeliefNPC.beliefs import BELIEVES_FALSE, BELIEVES_TRUE
from BeliefNPC.policy import DialogueAction, PolicyWeights, TurnDecision, select_action
from BeliefNPC.retrieval import (
    FactRetriever,
    RetrievalMatch,
    makeDefaultRetriever,
    removePronouns,
    resolvePronouns,
    tokenize,
)
from BeliefNPC.world import NPC, Location, World, loadWorldFromFile

SpeechAct = Literal["question", "assertion"]

# A formatter takes (npc, decision, turn_record_or_None) and returns spoken NPC text.
ResponseFormatter = Callable[[NPC, TurnDecision, "TurnRecord | None"], str]

QUESTION_STARTERS = (
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
    "did",
    "do",
    "does",
    "was",
    "were",
    "is",
    "are",
    "can",
    "could",
    "would",
    "should",
    "have",
    "had",
)

NEGATION_PATTERN = re.compile(
    r"\b(?:not|never|no|false|lie|lies|lying|wrong|"
    r"didn't|wasn't|weren't|isn't|aren't|don't|doesn't|haven't|hasn't|hadn't|"
    r"won't|wouldn't|couldn't|shouldn't|can't|cannot)\b",
    re.IGNORECASE,
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def classify_speech_act(text: str) -> SpeechAct:
    """Classify player text as a 'question' or an 'assertion'."""
    stripped = text.strip()
    if not stripped:
        return "question"

    if stripped.endswith("?"):
        return "question"

    tokens = [tok.strip(".,!?;:\"'()").lower() for tok in stripped.split()]
    tokens = [tok for tok in tokens if tok]
    if not tokens:
        return "question"

    if tokens[0] in QUESTION_STARTERS:
        return "question"

    return "assertion"


def _infer_claimed_truth_value(text: str) -> bool:
    """True if the player asserts the fact as stated; False if they negate it."""
    negation_hits = len(NEGATION_PATTERN.findall(text))
    return negation_hits % 2 == 0


def _personalize_claim(npc: NPC, claim: str) -> str:
    """Convert raw policy claim syntax and third-person self-references into spoken first-person."""
    negated_prefix = "It is NOT true that:"
    is_negated = claim.startswith(negated_prefix)
    text = claim[len(negated_prefix):].strip() if is_negated else claim.strip()

    # Replace full name first, then individual name tokens (e.g., "Makarov" -> "I")
    targets = [npc.name] + [part for part in re.findall(r"[A-Za-z]+", npc.name) if len(part) >= 3]
    for target in targets:
        text = re.sub(rf"\b{re.escape(target)}'s\b", "my", text, flags=re.IGNORECASE)
        text = re.sub(rf"\b{re.escape(target)}\b", "I", text, flags=re.IGNORECASE)

    if is_negated:
        return f"That's not true — {text}"
    return text


def default_template_response(npc: NPC, decision: TurnDecision) -> str:
    """Deterministic fallback dialogue when no LLM client is provided."""
    action = decision.chosen_action
    raw_claim = decision.permitted_claim or decision.matched_fact_text or "that matter"

    if decision.permitted_truth_value is False and decision.permitted_claim:
        statement = decision.permitted_claim.replace("It is NOT true that: ", "")
        statement = _personalize_claim(npc, statement).rstrip(".")
        first_word = statement.split()[0]
        if first_word in ("The", "A", "An"):          # lowercase only common words, never "I" or names
            statement = first_word.lower() + statement[len(first_word):]
        return f"No. It's not true that {statement}."

    if action == DialogueAction.ADMIT_UNKNOWN:
        return "I don't know anything about that."
    if action == DialogueAction.ADMIT_UNSURE:
        prob_str = f"{decision.probability:.0%}" if decision.probability is not None else "uncertain"
        spoken = _personalize_claim(npc, raw_claim).rstrip(".")
        return f"I can't say for sure about that ({spoken}) — my confidence is only around {prob_str}."
    if action == DialogueAction.DEFLECT:
        return "You're asking the wrong questions in the wrong room."
    if action == DialogueAction.REFUSE:
        return "I'm not getting into that with you."
    return _personalize_claim(npc, raw_claim)

@dataclass
class TurnRecord:
    """Snapshot of a single dialogue/investigation turn for CLI and evaluation."""

    turn_index: int
    location_id: str
    npc_id: str
    player_input: str
    speech_act: SpeechAct
    npc_response: str
    decision: TurnDecision
    trust_before: float
    trust_after: float
    belief_deltas: dict[str, float] = field(default_factory=dict)
    newly_unlocked: list[str] = field(default_factory=list)


class GameSession:
    """Mutable state for a single playthrough or evaluation run of a World."""

    def __init__(
        self,
        world: World,
        retriever: FactRetriever | None = None,
        policy_weights: PolicyWeights | None = None,
        formatter: ResponseFormatter | None = None,
        retrieval_threshold: float = 0.25,
    ) -> None:
        self.world = world
        self.retriever = retriever or makeDefaultRetriever(world.facts, retrieval_threshold)
        self.policy_weights = policy_weights or PolicyWeights()
        self.formatter = formatter or (lambda npc, decision, _rec: default_template_response(npc, decision))

        self.current_location_id: str = world.playerStart
        self.active_npc_id: str | None = None
        self.turn_count: int = 0
        self.history: list[TurnRecord] = []

        self.known_player_facts: set[str] = set()
        self.trust_by_npc: dict[str, float] = {
            npc_id: _clamp01(npc.initialTrust) for npc_id, npc in world.NPCs.items()
        }
        self.unlocked_facts_by_npc: dict[str, set[str]] = {
            npc_id: set() for npc_id in world.NPCs
        }
        self.mentioned_to_npc: dict[str, set[str]] = {npc_id: set() for npc_id in world.NPCs}
        self.gossip_seen_pairs: set[tuple[str, str, str]] = set()

        for npc in world.NPCs.values():
            self.evaluate_unlocks(npc)

    @classmethod
    def from_world_file(
        cls,
        path: str,
        retriever: FactRetriever | None = None,
        policy_weights: PolicyWeights | None = None,
        formatter: ResponseFormatter | None = None,
        retrieval_threshold: float = 0.25,
    ) -> "GameSession":
        world = loadWorldFromFile(path)
        return cls(
            world=world,
            retriever=retriever,
            policy_weights=policy_weights,
            formatter=formatter,
            retrieval_threshold=retrieval_threshold,
        )

    @property
    def current_location(self) -> Location:
        return self.world.locations[self.current_location_id]

    @property
    def active_npc(self) -> NPC | None:
        if self.active_npc_id is None:
            return None
        return self.world.NPCs.get(self.active_npc_id)

    def npcs_here(self) -> list[NPC]:
        return self.world.npcsAt(self.current_location_id)

    def connected_locations(self) -> list[Location]:
        return [
            self.world.locations[loc_id]
            for loc_id in self.current_location.connections
            if loc_id in self.world.locations
        ]

    def move(self, location_id: str) -> Location:
        """Move the player to a connected location."""
        if location_id not in self.current_location.connections:
            raise ValueError(
                f"Cannot move from '{self.current_location_id}' to '{location_id}': not connected."
            )
        self.current_location_id = location_id
        if self.active_npc is not None and self.active_npc.location != self.current_location_id:
            self.active_npc_id = None
        return self.current_location

    def talk_to(self, npc_id: str) -> NPC:
        """Select an NPC in the current location for conversation."""
        if npc_id not in self.world.NPCs:
            raise ValueError(f"Unknown NPC '{npc_id}'.")
        npc = self.world.NPCs[npc_id]
        if npc.location != self.current_location_id:
            raise ValueError(
                f"{npc.name} is at '{npc.location}', not at current location '{self.current_location_id}'."
            )
        self.active_npc_id = npc_id
        self.evaluate_unlocks(npc)
        return npc

    def discover_fact(self, fact_id: str, npc_id: str | None = None) -> None:
        """Record that the player discovered a fact; optionally mark it raised with `npc_id`."""
        if fact_id not in self.world.facts:
            raise ValueError(f"Unknown fact '{fact_id}'.")
        self.known_player_facts.add(fact_id)
        if npc_id is not None:
            if npc_id not in self.world.NPCs:
                raise ValueError(f"Unknown NPC '{npc_id}'.")
            self.mentioned_to_npc[npc_id].add(fact_id)
            self.evaluate_unlocks(self.world.NPCs[npc_id])

    def evaluate_unlocks(self, npc: NPC) -> list[str]:
        """Check unlock rules for `npc` against clues raised with them and return newly unlocked IDs."""
        unlocked_set = self.unlocked_facts_by_npc.setdefault(npc.npcId, set())
        newly_unlocked: list[str] = []

        mentioned = self.mentioned_to_npc.get(npc.npcId, set())
        for unlock in npc.unlocks:
            matched_count = sum(1 for req_id in unlock.required if req_id in mentioned)
            if matched_count >= unlock.minRequired:
                for fact_id in unlock.reveals:
                    if fact_id not in unlocked_set:
                        unlocked_set.add(fact_id)
                        newly_unlocked.append(fact_id)

        return newly_unlocked

    def active_secrets_for(self, npc: NPC) -> set[str]:
        """Secrets `npc` still guards (i.e., not yet unlocked)."""
        unlocked = self.unlocked_facts_by_npc.get(npc.npcId, set())
        return set(npc.secrets) - unlocked

    def active_cover_story_for(self, npc: NPC) -> dict[str, bool]:
        """Cover-story overrides `npc` still maintains (i.e., not yet unlocked)."""
        unlocked = self.unlocked_facts_by_npc.get(npc.npcId, set())
        return {
            fact_id: val
            for fact_id, val in npc.coverStory.items()
            if fact_id not in unlocked
        }

    def _speaker_alias(self, npc: NPC) -> str:
        """Resolve 'you'/'your' to the entity label most likely to match world facts."""
        alias = self.retriever.shortNameFor(npc.name)
        alias_lower = alias.lower()
        if any(alias_lower in tokenize(f.text) for f in self.world.facts.values()):
            return alias
        if npc.role:
            return npc.role
        return alias

    def _record_topic_mentioned(self, npc: NPC, fact_id: str) -> None:
        """Mark known prerequisites as raised when the player confronts `npc` with a clue or reveal."""
        if fact_id in self.known_player_facts:
            self.mentioned_to_npc[npc.npcId].add(fact_id)

        for unlock in npc.unlocks:
            if fact_id in unlock.reveals:
                for req_id in unlock.required:
                    if req_id in self.known_player_facts:
                        self.mentioned_to_npc[npc.npcId].add(req_id)

    def _update_trust_and_beliefs(
        self,
        npc: NPC,
        match: RetrievalMatch | None,
        speech_act: SpeechAct,
        player_input: str,
    ) -> tuple[float, float, dict[str, float]]:
        """Update NPC beliefs and trust from player input; return (trust_before, trust_after, deltas)."""
        trust_before = self.trust_by_npc[npc.npcId]
        before_snapshot = npc.beliefs.snapshot()

        if match is None:
            return trust_before, trust_before, {}

        fact = match.fact
        fact_id = fact.factID

        self._record_topic_mentioned(npc, fact_id)

        if speech_act != "assertion":
            return trust_before, trust_before, {}

        claimed_value = _infer_claimed_truth_value(player_input)
        prior_stance = npc.beliefs.stance(fact_id) if npc.beliefs.knowsAbout(fact_id) else None
        prior_source = npc.beliefs.source(fact_id) if npc.beliefs.knowsAbout(fact_id) else None

        trust_delta = 0.0
        if prior_stance == BELIEVES_TRUE:
            trust_delta = 0.05 if claimed_value else (-0.15 if prior_source == "witnessed" else 0)
        elif prior_stance == BELIEVES_FALSE:
            trust_delta = 0.05 if not claimed_value else (-0.15 if prior_source == "witnessed" else 0)

        trust_after = _clamp01(trust_before + trust_delta)
        self.trust_by_npc[npc.npcId] = trust_after

        # trust 0 -> reliability 0.5 (claim tells me nothing); trust 1 -> reliability 1.0
        reliability = 0.5 + 0.5 * trust_after

        npc.beliefs.hear(fact_id, claimed_value, reliability, "told:player")

        after_snapshot = npc.beliefs.snapshot()
        all_fact_ids = set(before_snapshot) | set(after_snapshot)
        deltas: dict[str, float] = {}
        for fid in all_fact_ids:
            p_before = before_snapshot.get(fid, 0.5)
            p_after = after_snapshot.get(fid, 0.5)
            diff = p_after - p_before
            if abs(diff) > 1e-6:
                deltas[fid] = round(diff, 4)

        return trust_before, trust_after, deltas

    def step(
        self,
        player_input: str,
        npc_id: str | None = None,
        formatter: ResponseFormatter | None = None,
    ) -> TurnRecord:
        """Process one player turn against `npc_id` (or `active_npc_id`) and return a TurnRecord."""
        target_id = npc_id or self.active_npc_id
        if target_id is None:
            raise ValueError("No active NPC selected. Call talk_to(npc_id) or pass npc_id.")

        npc = self.talk_to(target_id) if npc_id is not None else self.active_npc
        assert npc is not None

        speech_act = classify_speech_act(player_input)
        speaker_name = self._speaker_alias(npc)
        match = self.retriever.matchFactForNpc(
            resolvePronouns(player_input, speaker_name),
            npc.beliefs,
            contentQuery=removePronouns(player_input),
        )
        trust_before, trust_after, deltas = self._update_trust_and_beliefs(
            npc, match, speech_act, player_input
        )
        newly_unlocked = self.evaluate_unlocks(npc)

        decision: TurnDecision = select_action(
            query=player_input,
            npc=npc,
            trust=trust_after,
            match=match,
            belief_state=npc.beliefs,
            active_secrets=self.active_secrets_for(npc),
            active_cover_story=self.active_cover_story_for(npc),
            weights=self.policy_weights,
        )

        if decision.chosen_action == DialogueAction.ANSWER_TRUTHFULLY and decision.matched_fact_id:
            self.known_player_facts.add(decision.matched_fact_id)

        render_fn = formatter or self.formatter
        self.turn_count += 1

        provisional_record = TurnRecord(
            turn_index=self.turn_count,
            location_id=self.current_location_id,
            npc_id=npc.npcId,
            player_input=player_input,
            speech_act=speech_act,
            npc_response="",
            decision=decision,
            trust_before=trust_before,
            trust_after=trust_after,
            belief_deltas=deltas,
            newly_unlocked=newly_unlocked,
        )
        provisional_record.npc_response = render_fn(npc, decision, provisional_record)

        self.history.append(provisional_record)
        return provisional_record

    def accuse(
        self,
        culprit_id: str,
        evidence_ids: list[str] | set[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate a final accusation against `world.solution` using discovered evidence."""
        if culprit_id not in self.world.NPCs:
            raise ValueError(f"Unknown NPC '{culprit_id}'.")

        solution = self.world.solution or {}
        expected_culprit = solution.get("culprit")
        key_evidence = set(solution.get("keyEvidence", []))

        submitted = set(evidence_ids) if evidence_ids is not None else set(self.known_player_facts)
        matched_evidence = sorted(submitted & key_evidence)
        missing_evidence = sorted(key_evidence - submitted)

        culprit_correct = culprit_id == expected_culprit
        evidence_recall = (len(matched_evidence) / len(key_evidence)) if key_evidence else 1.0

        return {
            "solved": culprit_correct and evidence_recall >= 0.5,
            "culprit_correct": culprit_correct,
            "accused_id": culprit_id,
            "expected_culprit": expected_culprit,
            "matched_evidence": matched_evidence,
            "missing_evidence": missing_evidence,
            "evidence_recall": round(evidence_recall, 3),
            "turns_taken": self.turn_count,
        }