"""Expected-utility action selection for belief-driven NPCs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from BeliefNPC.beliefs import (
    BELIEF_THRESHOLD,
    BELIEVES_FALSE,
    BELIEVES_TRUE,
    UNKNOWN,
    UNSURE,
    BeliefState,
)
from BeliefNPC.retrieval import RetrievalMatch
from BeliefNPC.world import Fact, NPC


class DialogueAction(str, Enum):
    """Discrete response actions available to an NPC on a turn."""

    ANSWER_TRUTHFULLY = "answer_truthfully"
    LIE_COVER_STORY = "lie_cover_story"
    ADMIT_UNSURE = "admit_unsure"
    ADMIT_UNKNOWN = "admit_unknown"
    DEFLECT = "deflect"
    REFUSE = "refuse"


@dataclass(frozen=True)
class PolicyWeights:
    """Tunables for expected-utility scoring and ablation studies."""

    # ADMIT_UNKNOWN
    unknown_no_match_or_stance: float = 1.25
    unknown_low_similarity: float = 0.45
    unknown_known_penalty: float = 1.50

    # ADMIT_UNSURE
    unsure_uncertainty_gain: float = 1.15
    unsure_trust_gain: float = 0.35
    unsure_cover_penalty: float = 0.80

    # ANSWER_TRUTHFULLY
    truth_certainty_sim: float = 1.20
    truth_trust_gain: float = 0.45
    truth_secret_guard_penalty: float = 1.10
    truth_cover_penalty: float = 0.90

    # LIE_COVER_STORY
    lie_similarity_gain: float = 0.65
    lie_distrust_gain: float = 0.70
    lie_secret_gain: float = 0.55
    lie_high_trust_decay: float = 0.85

    # DEFLECT
    deflect_distrust_sim: float = 0.55
    deflect_guarded_secret: float = 0.45
    deflect_persona_evasion: float = 0.35

    # REFUSE
    refuse_secret_distrust: float = 0.90
    refuse_high_stakes_distrust: float = 0.35
    refuse_trust_penalty: float = 0.50


@dataclass
class TurnDecision:
    """Full policy output for a single NPC turn, used by LLM and CLI layers."""

    query: str
    npc_id: str
    trust: float
    matched_fact_id: str | None
    matched_fact_text: str | None
    similarity_score: float
    probability: float | None
    stance: str
    source: str | None
    is_secret: bool
    has_cover_story: bool
    chosen_action: DialogueAction
    action_utilities: dict[DialogueAction, float] = field(default_factory=dict)
    permitted_claim: str | None = None
    permitted_truth_value: bool | None = None
    rationale: str = ""


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _infer_persona_evasion(npc: NPC) -> float:
    """Lightweight heuristic from NPC role/persona text for deflection utility."""
    text = f"{npc.role} {npc.persona}".lower()
    score = 0.0
    for keyword, weight in (
        ("deflect", 0.45),
        ("evasive", 0.45),
        ("guarded", 0.35),
        ("menacing", 0.25),
        ("nervous", 0.20),
        ("scared", 0.20),
        ("hiding", 0.30),
    ):
        if keyword in text:
            score += weight
    return _clamp01(score)


def _is_high_stakes_fact(fact: Fact | None) -> bool:
    if fact is None:
        return False
    high_stakes_tags = {"crime", "culprit", "motive", "clue"}
    return bool(high_stakes_tags & set(fact.tags or ()))


def _build_permitted_payload(
    action: DialogueAction,
    fact: Fact | None,
    probability: float | None,
    active_cover_story: dict[str, bool],
) -> tuple[str | None, bool | None]:
    """Derive the exact claim and polarity the language layer may express."""
    if fact is None or action in (
        DialogueAction.ADMIT_UNKNOWN,
        DialogueAction.DEFLECT,
        DialogueAction.REFUSE,
    ):
        return None, None

    if action == DialogueAction.ADMIT_UNSURE:
        return fact.text, None

    if action == DialogueAction.LIE_COVER_STORY:
        assert fact.factID in active_cover_story
        lie_value = bool(active_cover_story[fact.factID])
        claim = (
            fact.text
            if lie_value
            else f"It is NOT true that: {fact.text}"
        )
        return claim, lie_value

    # DialogueAction.ANSWER_TRUTHFULLY
    prob = 0.5 if probability is None else probability
    truth_value = prob >= 0.5
    claim = fact.text if truth_value else f"It is NOT true that: {fact.text}"
    return claim, truth_value


def select_action(
    query: str,
    npc: NPC,
    trust: float,
    match: RetrievalMatch | None,
    belief_state: BeliefState | None = None,
    active_secrets: set[str] | None = None,
    active_cover_story: dict[str, bool] | None = None,
    weights: PolicyWeights | None = None,
    extra_context: dict[str, Any] | None = None,
) -> TurnDecision:
    """Compute expected utilities across dialogue actions and pick the best one."""
    del extra_context  # Reserved for future session/context features without breaking API.

    w = weights or PolicyWeights()
    state = belief_state or npc.beliefs
    trust_val = _clamp01(trust)

    secrets_set = set(npc.secrets) if active_secrets is None else set(active_secrets)
    cover_map = dict(npc.coverStory) if active_cover_story is None else dict(active_cover_story)

    fact: Fact | None = match.fact if match is not None else None
    fact_id: str | None = fact.factID if fact is not None else None
    similarity = _clamp01(match.score) if match is not None else 0.0

    knows_about = fact_id is not None and state.knowsAbout(fact_id)
    probability = state.probability(fact_id) if knows_about and fact_id is not None else None
    stance = state.stance(fact_id) if knows_about and fact_id is not None else UNKNOWN
    source = state.source(fact_id) if knows_about and fact_id is not None else None

    is_secret = bool(fact_id and fact_id in secrets_set)
    has_cover = bool(fact_id and fact_id in cover_map)

    sec_flag = 1.0 if is_secret else 0.0
    cov_flag = 1.0 if has_cover else 0.0
    knows_flag = 1.0 if knows_about else 0.0
    high_stakes_flag = 1.0 if _is_high_stakes_fact(fact) else 0.0
    evasion = _infer_persona_evasion(npc)

    # Certainty in [0, 1]: 0.0 at p=0.5 (or unknown), 1.0 at p=0.0 or p=1.0.
    certainty = abs(2.0 * probability - 1.0) if probability is not None else 0.0

    no_match_or_unknown = 1.0 if (fact is None or stance == UNKNOWN) else 0.0

    eu_unknown = (
        w.unknown_no_match_or_stance * no_match_or_unknown
        + w.unknown_low_similarity * (1.0 - similarity)
        - w.unknown_known_penalty * knows_flag
    )

    eu_unsure = (
        w.unsure_uncertainty_gain * (1.0 - certainty) * knows_flag
        + w.unsure_trust_gain * trust_val * (1.0 - sec_flag)
        - w.unsure_cover_penalty * cov_flag
    )

    eu_truth = (
        w.truth_certainty_sim * certainty * similarity * knows_flag
        + w.truth_trust_gain * trust_val * knows_flag
        - w.truth_secret_guard_penalty * sec_flag * (1.0 - trust_val)
        - w.truth_cover_penalty * cov_flag
    )

    eu_lie = cov_flag * (
        w.lie_similarity_gain * similarity
        + w.lie_distrust_gain * (1.0 - trust_val)
        + w.lie_secret_gain * sec_flag
        - w.lie_high_trust_decay * (trust_val ** 2)
    )

    eu_deflect = (
        w.deflect_distrust_sim * similarity * (1.0 - trust_val)
        + w.deflect_guarded_secret * sec_flag * (1.0 - cov_flag)
        + w.deflect_persona_evasion * evasion
    )

    eu_refuse = (
        w.refuse_secret_distrust * sec_flag * (1.0 - trust_val)
        + w.refuse_high_stakes_distrust * high_stakes_flag * (1.0 - trust_val)
        - w.refuse_trust_penalty * trust_val
    )

    utilities: dict[DialogueAction, float] = {
        DialogueAction.ANSWER_TRUTHFULLY: round(eu_truth, 4),
        DialogueAction.LIE_COVER_STORY: round(eu_lie, 4),
        DialogueAction.ADMIT_UNSURE: round(eu_unsure, 4),
        DialogueAction.ADMIT_UNKNOWN: round(eu_unknown, 4),
        DialogueAction.DEFLECT: round(eu_deflect, 4),
        DialogueAction.REFUSE: round(eu_refuse, 4),
    }

    # Mask structurally invalid actions so the NPC can't lie without a cover story
    # or claim to know a fact that didn't match or isn't in its belief state.
    eligible: list[DialogueAction] = []
    for action in DialogueAction:
        if action == DialogueAction.LIE_COVER_STORY and not has_cover:
            continue
        if action in (DialogueAction.ANSWER_TRUTHFULLY, DialogueAction.ADMIT_UNSURE) and not knows_about:
            continue
        if action == DialogueAction.ADMIT_UNKNOWN and knows_about and stance != UNSURE:
            # Allow ADMIT_UNKNOWN when no match or stance is UNKNOWN/UNSURE.
            pass
        eligible.append(action)

    # Prefer safer non-fabricating/non-leaking actions on exact ties.
    tie_priority = {
        DialogueAction.ADMIT_UNKNOWN: 0,
        DialogueAction.ADMIT_UNSURE: 1,
        DialogueAction.DEFLECT: 2,
        DialogueAction.REFUSE: 3,
        DialogueAction.ANSWER_TRUTHFULLY: 4,
        DialogueAction.LIE_COVER_STORY: 5,
    }

    chosen = max(
        eligible,
        key=lambda act: (utilities[act], -tie_priority[act]),
    )

    permitted_claim, permitted_truth = _build_permitted_payload(
        chosen, fact, probability, cover_map
    )

    prob_str = f"{probability:.2f}" if probability is not None else "N/A"
    rationale = (
        f"Chose {chosen.value} (EU={utilities[chosen]:.3f}) for fact={fact_id or 'None'} "
        f"[sim={similarity:.2f}, P(T)={prob_str}, stance={stance}, trust={trust_val:.2f}, "
        f"secret={is_secret}, cover={has_cover}]."
    )

    return TurnDecision(
        query=query,
        npc_id=npc.npcId,
        trust=trust_val,
        matched_fact_id=fact_id,
        matched_fact_text=fact.text if fact is not None else None,
        similarity_score=similarity,
        probability=probability,
        stance=stance,
        source=source,
        is_secret=is_secret,
        has_cover_story=has_cover,
        chosen_action=chosen,
        action_utilities=utilities,
        permitted_claim=permitted_claim,
        permitted_truth_value=permitted_truth,
        rationale=rationale,
    )