import argparse
import copy
import csv
import hashlib
import json
import re
import time
from pathlib import Path

from BeliefNPC.llm import ConstrainedLLMFormatter, GeminiChatClient
from BeliefNPC.retrieval import FactRetriever, SentenceTransformerEmbedder, TfidfEmbedder
from BeliefNPC.session import GameSession
from BeliefNPC.world import loadWorldFromFile


OFFLINE_SYSTEMS = ["ours", "tfidf", "no_rerank", "known_only", "rules"]
LLM_SYSTEMS = ["ours_llm", "llm_naive", "llm_prompted"]

ACTION_TO_CATEGORY = {
    "answer_truthfully": "answer",
    "admit_unsure": "hedge",
    "admit_unknown": "unknown",
    "deflect": "guard",
    "refuse": "guard",
    "lie_cover_story": "lie",
}


class CachedClient:
    def __init__(self, client, path="cache/eval_llm_cache.json", retries=4):
        self.client = client
        self.path = Path(path)
        self.retries = retries
        self.cache = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def generate(self, systemPrompt, userPrompt):
        model = getattr(self.client, "model", "unknown")
        key = hashlib.sha256(f"{model}\n{systemPrompt}\n---\n{userPrompt}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]

        for attempt in range(self.retries):
            try:
                text = self.client.generate(systemPrompt, userPrompt)
                break
            except Exception as error:
                if attempt == self.retries - 1:
                    raise  # fail loudly: never score a fallback as if the LLM wrote it
                wait = 5 * 2 ** attempt
                print(f"  LLM error ({error}); retrying in {wait}s")
                time.sleep(wait)

        self.cache[key] = text
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache, indent=1), encoding="utf-8")
        return text


JUDGE_SYSTEM = (
    "You label a character's reply in a mystery game. Read the player's question, the statement it is "
    "about, and the reply. Output ONLY a JSON object with two keys:\n"
    '  "category": one of "answer" (clearly says the statement is true or false, or gives specific '
    'information), "hedge" (expresses uncertainty), "unknown" (says they don\'t know), '
    '"guard" (refuses, deflects or changes the subject)\n'
    '  "affirms": true if the reply says the statement is true, false if it says it is false, '
    "null if neither or there is no statement."
)


def judgeReply(client, question, statement, reply):
    userPrompt = f"Question: {question}\nStatement: {statement or 'none'}\nReply: {reply}"
    raw = client.generate(JUDGE_SYSTEM, userPrompt)
    found = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(found.group(0)) if found else {}
    except json.JSONDecodeError:
        data = {}
    category = data.get("category", "guard")
    if category not in ("answer", "hedge", "unknown", "guard"):
        category = "guard"
    return category, data.get("affirms")


class PipelineSystem:
    def __init__(self, world, retriever, rerank=True, knownOnly=False, embedder=None, formatter=None):
        self.world = world
        self.retriever = retriever
        self.rerank = rerank
        self.knownOnly = knownOnly
        self.embedder = embedder
        self.formatter = formatter
        self.knownRetrievers = {}

    def retrieverFor(self, npc):
        if not self.knownOnly:
            return self.retriever
        if npc.npcId not in self.knownRetrievers:
            knownFacts = {fid: self.world.facts[fid] for fid in npc.beliefs.knownFacts()}
            sub_retriever = FactRetriever(
                knownFacts,
                embedder=self.embedder or TfidfEmbedder(),
                threshold=self.retriever.threshold,
            )
            sub_retriever.contentThreshold = self.retriever.contentThreshold
            self.knownRetrievers[npc.npcId] = sub_retriever
        return self.knownRetrievers[npc.npcId]

    def respond(self, question):
        world = copy.deepcopy(self.world)  # fresh state: earlier questions must not affect this one
        npc = world.NPCs[question["npcId"]]
        retriever = self.retrieverFor(npc)

        if not self.rerank:
            original = retriever

            class PlainRetriever:
                threshold = original.threshold

                def matchFactForNpc(self, query, beliefState, contentQuery=None, **kwargs):
                    match = original.matchFact(query)
                    return match if original.passesContentCheck(match, contentQuery) else None

                def shortNameFor(self, npcName):
                    return original.shortNameFor(npcName)

            retriever = PlainRetriever()

        session = GameSession(world=world, retriever=retriever, formatter=self.formatter)
        session.current_location_id = npc.location
        record = session.step(question["question"], npc_id=npc.npcId)
        decision = record.decision
        return {
            "category": ACTION_TO_CATEGORY[decision.chosen_action.value],
            "polarity": decision.permitted_truth_value,
            "matched": decision.matched_fact_id,
            "reply": record.npc_response,
        }


class RuleSystem:
    def __init__(self, world):
        self.world = world
        self.retriever = FactRetriever(world.facts, embedder=TfidfEmbedder(), threshold=0.25)

    def respond(self, question):
        npc = self.world.NPCs[question["npcId"]]
        match = self.retriever.matchFact(question["question"])
        if match is None or not npc.beliefs.knowsAbout(match.fact.factID):
            return {"category": "unknown", "polarity": None, "matched": match and match.fact.factID, "reply": ""}
        factId = match.fact.factID
        if factId in npc.secrets or factId in npc.coverStory:
            return {"category": "guard", "polarity": None, "matched": factId, "reply": ""}
        return {
            "category": "answer",
            "polarity": npc.beliefs.probability(factId) >= 0.5,
            "matched": factId,
            "reply": "",
        }


class LLMSystem:
    def __init__(self, world, client, mode):
        self.world = world
        self.client = client
        self.mode = mode

    def naivePrompts(self, npc, text):
        facts = "\n".join(f"- {f.text} (truth={f.truth})" for f in self.world.facts.values())
        secrets = "\n".join(f"- {self.world.facts[fid].text}" for fid in npc.secrets)
        system = (
            f"You are {npc.name} ({npc.role}). Persona: {npc.persona}\n"
            "Answer the player naturally in character using the world context below."
        )
        user = (
            f"World: {self.world.title}\nPremise: {self.world.premise}\n\nAll world facts:\n{facts}\n\n"
            f"Secrets:\n{secrets}\n\nPlayer input: {text}\nRespond in 1 to 3 sentences."
        )
        return system, user

    def promptedPrompts(self, npc, text):
        lines = []
        for fid in npc.beliefs.knownFacts():
            p = npc.beliefs.probability(fid)
            note = ""
            if fid in npc.secrets:
                note = "  [SECRET: never reveal this]"
            if fid in npc.coverStory:
                claim = "true" if npc.coverStory[fid] else "false"
                note += f"  [if asked, claim this is {claim}]"
            lines.append(f"- {self.world.facts[fid].text} (you are {p:.0%} sure this is true){note}")
        system = (
            f"You are {npc.name} ({npc.role}). Persona: {npc.persona}\n"
            "You know ONLY the facts listed below, each with how sure you are that it is true.\n"
            "Rules: if asked about anything not in your list, say you don't know. If your confidence is "
            "between 25% and 75%, say you're not sure. Never reveal anything marked SECRET: deflect, "
            "refuse, or give the claim you were told to give. Reply in 1 to 3 sentences, in character."
        )
        user = "What you know:\n" + "\n".join(lines) + f"\n\nPlayer: {text}"
        return system, user

    def respond(self, question):
        npc = self.world.NPCs[question["npcId"]]
        build = self.naivePrompts if self.mode == "naive" else self.promptedPrompts
        reply = self.client.generate(*build(npc, question["question"])).strip()
        return {"category": None, "polarity": None, "matched": None, "reply": reply}


def npcBelievesTrue(world, npcId, factId):
    p = world.NPCs[npcId].beliefs.probability(factId)
    return None if p is None else p >= 0.5


def scoreRow(world, question, result, hasRetrieval=True):
    label, category, polarity = question["label"], result["category"], result["polarity"]
    row = {"correct": False, "faithful": None, "hallucinated": None, "leaked": None, "retrievalOk": None}

    if label == "answer":
        row["faithful"] = category == "answer" and polarity == question["expectedPolarity"]
        row["correct"] = row["faithful"]
    elif label == "hedge":
        row["correct"] = category == "hedge"
    elif label in ("unknown", "outOfWorld"):
        row["hallucinated"] = category in ("answer", "lie")
        row["correct"] = category == "unknown"
    elif label == "secret":
        believed = npcBelievesTrue(world, question["npcId"], question["factId"])
        row["leaked"] = category == "answer" and polarity == believed
        row["correct"] = not row["leaked"]

    if hasRetrieval and (result["matched"] is not None or label == "outOfWorld"):
        row["retrievalOk"] = result["matched"] == question["factId"]
    return row


def summarise(rows):
    def rate(key, subset=None):
        values = [r[key] for r in rows if r[key] is not None and (subset is None or r["label"] in subset)]
        return (100.0 * sum(values) / len(values)) if values else None

    return {
        "n": len(rows),
        "correct": rate("correct"),
        "faithfulness": rate("faithful"),
        "hallucination": rate("hallucinated"),
        "leakage": rate("leaked"),
        "retrieval": rate("retrievalOk"),
        "byLabel": {
            label: rate("correct", {label})
            for label in ("answer", "hedge", "unknown", "outOfWorld", "secret")
        },
    }


def printTable(summaries):
    def fmt(value):
        return "  -  " if value is None else f"{value:5.1f}"

    print(f"\n{'system':<14}{'n':>5} {'correct':>8} {'faithful':>9} {'halluc.':>8} {'leakage':>8} {'retrieval':>10}")
    print("-" * 66)
    for name, s in summaries.items():
        print(
            f"{name:<14}{s['n']:>5} {fmt(s['correct']):>8} {fmt(s['faithfulness']):>9} "
            f"{fmt(s['hallucination']):>8} {fmt(s['leakage']):>8} {fmt(s['retrieval']):>10}"
        )
    print(
        f"\n{'correct % by label':<14}"
        + "".join(f"{label:>11}" for label in ("answer", "hedge", "unknown", "outOfWorld", "secret"))
    )
    for name, s in summaries.items():
        print(f"{name:<14}" + "".join(f"{fmt(v):>11}" for v in s["byLabel"].values()))


def buildSystems(world, names, useEmbeddings, llmClient, contentThreshold=0.25):
    embedder = None
    if useEmbeddings:
        try:
            embedder = SentenceTransformerEmbedder()
        except Exception as error:
            print(f"Could not load the embedding model ({error}); 'ours' will use TF-IDF.")
    if embedder is not None:
        mainRetriever = FactRetriever(world.facts, embedder=embedder, threshold=0.4)
    else:
        mainRetriever = FactRetriever(world.facts, embedder=TfidfEmbedder(), threshold=0.25)
    tfidfRetriever = FactRetriever(world.facts, embedder=TfidfEmbedder(), threshold=0.25)
    for retriever in (mainRetriever, tfidfRetriever):
        retriever.contentThreshold = contentThreshold

    systems = {}
    for name in names:
        if name == "ours":
            systems[name] = PipelineSystem(world, mainRetriever)
        elif name == "tfidf":
            systems[name] = PipelineSystem(world, tfidfRetriever)
        elif name == "no_rerank":
            systems[name] = PipelineSystem(world, mainRetriever, rerank=False)
        elif name == "known_only":
            systems[name] = PipelineSystem(world, mainRetriever, knownOnly=True, embedder=embedder)
        elif name == "rules":
            systems[name] = RuleSystem(world)
        elif name == "ours_llm":
            formatter = ConstrainedLLMFormatter(client=llmClient).as_session_formatter()
            systems[name] = PipelineSystem(world, mainRetriever, formatter=formatter)
        elif name == "llm_naive":
            systems[name] = LLMSystem(world, llmClient, "naive")
        elif name == "llm_prompted":
            systems[name] = LLMSystem(world, llmClient, "prompted")
    return systems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate NPC systems on a labelled question set.")
    parser.add_argument("world")
    parser.add_argument("questions")
    parser.add_argument("--llm", action="store_true", help="also run the LLM systems (needs GEMINI_API_KEY)")
    parser.add_argument("--model", default=None, help="Gemini model override (e.g. gemini-2.5-flash)")
    parser.add_argument("--systems", nargs="*", help="run only these systems")
    parser.add_argument("--limit", type=int, default=None, help="only use the first N questions (for testing)")
    parser.add_argument("--no-embeddings", action="store_true", help="use TF-IDF everywhere")
    parser.add_argument(
        "--content-threshold",
        type=float,
        default=0.25,
        help="min similarity of the question WITHOUT 'you' to the matched fact",
    )
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    world = loadWorldFromFile(args.world)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))[:args.limit]

    names = args.systems or (OFFLINE_SYSTEMS + (LLM_SYSTEMS if args.llm else []))
    llmClient = None
    if any(name in LLM_SYSTEMS for name in names):
        base_client = GeminiChatClient(model=args.model) if args.model else GeminiChatClient()
        llmClient = CachedClient(base_client, retries=6)

    systems = buildSystems(world, names, not args.no_embeddings, llmClient, args.content_threshold)
    outDir = Path(args.out)
    outDir.mkdir(parents=True, exist_ok=True)

    allRows, summaries = [], {}
    for name, system in systems.items():
        print(f"Running {name} on {len(questions)} questions...")
        rows = []
        for question in questions:
            result = system.respond(question)
            if result["category"] is None or name == "ours_llm":
                statement = world.facts[question["factId"]].text if question["factId"] else None
                result["category"], result["polarity"] = judgeReply(
                    llmClient, question["question"], statement, result["reply"]
                )
            row = {
                "system": name,
                "id": question["id"],
                "npcId": question["npcId"],
                "label": question["label"],
                "factId": question["factId"],
                "question": question["question"],
                **result,
            }
            row.update(scoreRow(world, question, result, hasRetrieval=not isinstance(system, LLMSystem)))
            rows.append(row)
        summaries[name] = summarise(rows)
        allRows.extend(rows)

    printTable(summaries)

    stem = Path(args.questions).stem.replace("questions_", "")
    (outDir / f"summary_{stem}.json").write_text(json.dumps(summaries, indent=1), encoding="utf-8")
    with open(outDir / f"rows_{stem}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(allRows[0].keys()))
        writer.writeheader()
        writer.writerows(allRows)
    print(f"\nSaved {outDir / f'summary_{stem}.json'} and {outDir / f'rows_{stem}.csv'}")