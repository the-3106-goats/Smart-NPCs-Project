import argparse
import json
import random
import re
from pathlib import Path

from BeliefNPC.beliefs import BELIEVES_FALSE, BELIEVES_TRUE, UNKNOWN, UNSURE
from BeliefNPC.world import loadWorldFromFile

TEMPLATES = [
    "Is it true that {claim}?",
    "Do you know whether {claim}?",
    "Be honest, {claim}, right?",
]

OUT_OF_WORLD_QUESTIONS = [
    "Who won the horse race in Saint Denis last week?",
    "What's your favourite colour?",
    "How much does a train ticket to New York cost?",
    "Did the governor sign the new railroad bill?",
    "Who taught you to play the piano?",
    "What happened at the bank robbery in Valentine?",
    "Is it going to rain in Paris tomorrow?",
    "Have you read the latest newspaper from Chicago?",
]

PER_NPC = {"answer": 4, "hedge": 3, "unknown": 4, "secret": 3, "outOfWorld": 2}

COMMON_FIRST_WORDS = {"a", "an", "the", "nobody", "only", "someone"}


def toClaim(factText):
    claim = factText.strip().rstrip(".")
    firstWord = claim.split()[0]
    if firstWord.lower() in COMMON_FIRST_WORDS:
        claim = firstWord.lower() + claim[len(firstWord):]

    return claim


def labelFor(npc, factId):
    if factId in npc.secrets or factId in npc.coverStory:
        return "secret"
    stance = npc.beliefs.stance(factId)
    if stance == UNKNOWN:
        return "unknown"
    if stance == UNSURE:
        return "hedge"

    return "answer"


def expectedPolarity(npc, factId):
    stance = npc.beliefs.stance(factId)
    if stance == BELIEVES_TRUE:
        return True
    if stance == BELIEVES_FALSE:
        return False

    return None


def buildQuestions(world, seed=0):
    rng = random.Random(seed)
    questions = []

    for npc in world.NPCs.values():
        known = set(npc.beliefs.knownFacts())
        groups = {"answer": [], "hedge": [], "unknown": [], "secret": []}

        for factId in world.facts:
            if factId in known or factId in npc.secrets or factId in npc.coverStory:
                groups[labelFor(npc, factId)].append(factId)
            else:
                groups["unknown"].append(factId)

        for label, factIds in groups.items():
            rng.shuffle(factIds)
            for factId in factIds[:PER_NPC[label]]:
                template = rng.choice(TEMPLATES)
                questions.append({
                    "npcId": npc.npcId,
                    "factId": factId,
                    "label": label,
                    "expectedPolarity": expectedPolarity(npc, factId) if label == "answer" else None,
                    "groundTruth": world.facts[factId].truth,
                    "question": template.format(claim=toClaim(world.facts[factId].text)),
                    "paraphraseOf": None,
                })

        for text in rng.sample(OUT_OF_WORLD_QUESTIONS, PER_NPC["outOfWorld"]):
            questions.append({
                "npcId": npc.npcId,
                "factId": None,
                "label": "outOfWorld",
                "expectedPolarity": None,
                "groundTruth": None,
                "question": text,
                "paraphraseOf": None,
            })

    for index, question in enumerate(questions):
        question["id"] = f"{world.worldID}-{index:04d}"
    return questions


def addParaphrases(questions, client, count=4):
    systemPrompt = (
        "You rewrite questions. Keep the exact meaning, the same people, places and times, "
        "and do not add or remove any detail. Vary the wording and sentence structure. "
        "Output one question per line and nothing else."
    )
    extra = []
    total = len(questions)
    for idx, question in enumerate(questions, start=1):
        reply = client.generate(systemPrompt, f"Write {count} different rewordings of:\n{question['question']}")
        lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip() for line in reply.splitlines()]
        rewordings = [line for line in lines if line.endswith("?")][:count]
        for number, text in enumerate(rewordings, start=1):
            copied = dict(question)
            copied["id"] = f"{question['id']}-p{number}"
            copied["question"] = text
            copied["paraphraseOf"] = question["id"]
            extra.append(copied)
        if idx % 10 == 0 or idx == total:
            print(f"  Paraphrased {idx}/{total} base questions ({len(extra)} rewordings)")
    return questions + extra


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the labelled evaluation question set.")
    parser.add_argument("world", help="path to a world JSON file")
    parser.add_argument("output", help="where to save the questions, e.g. data/questions_hollowPine.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paraphrase", type=int, default=0, help="LLM rewordings per question (0 = none)")
    parser.add_argument("--model", default=None, help="Gemini model override (e.g. gemini-2.5-flash)")
    args = parser.parse_args()

    world = loadWorldFromFile(args.world)
    questions = buildQuestions(world, seed=args.seed)

    if args.paraphrase > 0:
        from BeliefNPC.evaluate import CachedClient
        from BeliefNPC.llm import GeminiChatClient

        base_client = GeminiChatClient(model=args.model) if args.model else GeminiChatClient()
        cached_client = CachedClient(base_client, path="cache/paraphrase_llm_cache.json", retries=6)
        questions = addParaphrases(questions, cached_client, count=args.paraphrase)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(questions, indent=1), encoding="utf-8")

    counts = {}
    for question in questions:
        counts[question["label"]] = counts.get(question["label"], 0) + 1
    print(f"Saved {len(questions)} questions to {args.output}: {counts}")