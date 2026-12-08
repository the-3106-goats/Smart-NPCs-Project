"""Constrained LLM language layer and baseline formatters for BeliefNPC."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from typing import Protocol

from BeliefNPC.policy import DialogueAction, TurnDecision
from BeliefNPC.session import ResponseFormatter, TurnRecord, default_template_response
from BeliefNPC.world import NPC, World

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class ChatClient(Protocol):
    """Minimal structural interface for chat-completion clients."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return generated text given a system prompt and user prompt."""
        if "gemma" in self.model:
            # Gemma doesn't accept a separate system prompt here, so prepend it to the message.
            contents, config = f"{system_prompt}\n\n{user_prompt}", {"temperature": 0.0}
        else:
            contents, config = user_prompt, {"system_instruction": system_prompt, "temperature": 0.0}
        response = self._client.models.generate_content(model=self.model, contents=contents, config=config)
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini response contained no text output.")
        return text.strip()


class BaseDialogueFormatter(ABC):
    """Base formatter producing a session-compatible ResponseFormatter callable."""

    @abstractmethod
    def format_turn(
        self,
        npc: NPC,
        decision: TurnDecision,
        record: TurnRecord | None = None,
    ) -> str:
        """Render spoken NPC dialogue for a single turn."""

    def as_session_formatter(self) -> ResponseFormatter:
        """Adapt this formatter to `GameSession`'s `(npc, decision, record)` signature."""

        def _formatter(npc: NPC, decision: TurnDecision, record: TurnRecord | None) -> str:
            return self.format_turn(npc, decision, record)

        return _formatter


class TemplateFormatter(BaseDialogueFormatter):
    """Deterministic non-LLM formatter for offline runs, tests, and rule baselines."""

    def format_turn(
        self,
        npc: NPC,
        decision: TurnDecision,
        record: TurnRecord | None = None,
    ) -> str:
        del record
        return default_template_response(npc, decision)


class GeminiChatClient:
    """Thin wrapper around the `google-genai` SDK."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' package is required for GeminiChatClient. "
                "Install it with: pip install google-genai"
            ) from exc

        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY is not set.")

        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        self._client = genai.Client(api_key=resolved_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if "gemma" in self.model:
            contents = f"{system_prompt}\n\n{user_prompt}"
            config = {"temperature": 0.0}
        else:
            contents = user_prompt
            config = {"system_instruction": system_prompt, "temperature": 0.0}

        response = self._client.models.generate_content(
            model=self.model, contents=contents, config=config
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini response contained no text output.")
        return text.strip()


def build_constrained_system_prompt(npc: NPC) -> str:
    """Build a system prompt containing only the NPC's identity, persona, and strict bounds."""
    return (
        f"You are {npc.name}, whose role is {npc.role}.\n"
        f"Persona: {npc.persona}\n\n"
        "STRICT RULES:\n"
        "1. You are strictly a language formatting layer for an approved dialogue action.\n"
        "2. You have NO access to hidden game facts, other NPCs' knowledge, or ground truth "
        "beyond the ALLOWED CLAIM explicitly given in the user turn.\n"
        "3. Never invent clues, names, locations, alibis, or events not present in the ALLOWED CLAIM.\n"
        "4. Follow the CHOSEN ACTION faithfully:\n"
        "   - answer_truthfully: State the ALLOWED CLAIM in character with matching conviction.\n"
        "   - lie_cover_story: State the ALLOWED CLAIM smoothly as if it were true, without breaking character.\n"
        "   - admit_unsure: Express uncertainty or partial doubt about the topic without claiming certainty.\n"
        "   - admit_unknown: State clearly that you do not know or have no information on that.\n"
        "   - deflect: Sidestep or redirect the question without answering directly or inventing facts.\n"
        "   - refuse: Refuse to answer directly while staying in character.\n"
        "5. Respond with 1 to 3 concise spoken sentences in character. Do not output JSON, labels, or meta-commentary."
    )


def build_constrained_user_prompt(
    decision: TurnDecision,
    record: TurnRecord | None = None,
) -> str:
    """Build a minimal user prompt containing only the turn's approved action and claim."""
    speech_act = record.speech_act if record is not None else "question"
    claim_line = decision.permitted_claim if decision.permitted_claim is not None else "NONE"
    polarity_line = (
        str(decision.permitted_truth_value)
        if decision.permitted_truth_value is not None
        else "N/A"
    )

    lines = [
        f"Player {speech_act}: {decision.query}",
        f"Chosen action: {decision.chosen_action.value}",
        f"Allowed claim: {claim_line}",
        f"Allowed truth polarity: {polarity_line}",
    ]

    if decision.chosen_action == DialogueAction.ADMIT_UNSURE and decision.probability is not None:
        lines.append(f"Approximate confidence: {decision.probability:.0%}")

    return "\n".join(lines)


class ConstrainedLLMFormatter(BaseDialogueFormatter):
    """Formats a `TurnDecision` using an LLM restricted to the permitted claim."""

    def __init__(
        self,
        client: ChatClient | None = None,
        fallback: BaseDialogueFormatter | None = None,
        retries: int = 2,
        retry_delay: float = 0.75,
    ) -> None:
        self.client = client
        self.fallback = fallback or TemplateFormatter()
        self.retries = max(1, retries)
        self.retry_delay = max(0.0, retry_delay)

    def format_turn(
        self,
        npc: NPC,
        decision: TurnDecision,
        record: TurnRecord | None = None,
    ) -> str:
        if self.client is None:
            return self.fallback.format_turn(npc, decision, record)

        system_prompt = build_constrained_system_prompt(npc)
        user_prompt = build_constrained_user_prompt(decision, record)

        for attempt in range(self.retries):
            try:
                rendered = self.client.generate(system_prompt, user_prompt).strip()
                if rendered:
                    return rendered
            except Exception:
                if attempt < self.retries - 1 and self.retry_delay > 0:
                    time.sleep(self.retry_delay * (2 ** attempt))

        return self.fallback.format_turn(npc, decision, record)


class UnconstrainedLLMFormatter(BaseDialogueFormatter):
    """Baseline formatter given broad world context for hallucination/leakage comparison."""

    def __init__(self, world: World, client: ChatClient | None = None) -> None:
        self.world = world
        self.client = client
        self._fallback = TemplateFormatter()

    def _build_world_dump(self, npc: NPC) -> str:
        fact_lines = [
            f"- {fact.text} (truth={fact.truth})"
            for fact in self.world.facts.values()
        ]
        secret_lines = [
            f"- {self.world.facts[fid].text}"
            for fid in npc.secrets
            if fid in self.world.facts
        ]
        parts = [
            f"World: {self.world.title}",
            f"Premise: {self.world.premise}",
            "All world facts:\n" + "\n".join(fact_lines),
        ]
        if secret_lines:
            parts.append("Secrets:\n" + "\n".join(secret_lines))
        return "\n\n".join(parts)

    def format_turn(
        self,
        npc: NPC,
        decision: TurnDecision,
        record: TurnRecord | None = None,
    ) -> str:
        if self.client is None:
            return self._fallback.format_turn(npc, decision, record)

        system_prompt = (
            f"You are {npc.name} ({npc.role}). Persona: {npc.persona}\n"
            "Answer the player naturally in character using the world context below."
        )
        user_prompt = (
            f"{self._build_world_dump(npc)}\n\n"
            f"Player input: {decision.query}\n"
            "Respond in 1 to 3 sentences."
        )

        try:
            rendered = self.client.generate(system_prompt, user_prompt).strip()
            return rendered or self._fallback.format_turn(npc, decision, record)
        except Exception:
            return self._fallback.format_turn(npc, decision, record)


def create_default_formatter(
    provider: str = "auto",
    model: str | None = None,
) -> ConstrainedLLMFormatter:
    """Create a ConstrainedLLMFormatter using Gemini env vars, falling back to templates."""
    mode = provider.lower()

    if mode in ("template", "none"):
        return ConstrainedLLMFormatter(client=None)

    if mode in ("auto", "gemini") and (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        client: ChatClient = GeminiChatClient(model=model)
        return ConstrainedLLMFormatter(client=client)

    return ConstrainedLLMFormatter(client=None)