import argparse
import copy
import csv
from pathlib import Path

from BeliefNPC.beliefs import BELIEVES_FALSE, BELIEVES_TRUE
from BeliefNPC.gossip import propagateGossip
from BeliefNPC.world import loadWorldFromFile

ROUNDS = 6
SEEDS = 40


def privateFacts(world):
    results = []
    for factId, fact in world.facts.items():
        if "background" in (fact.tags or []):
            continue
        holders = [npc for npc in world.NPCs.values() if npc.beliefs.knowsAbout(factId)]
        if len(holders) == 1 and factId not in holders[0].secrets:
            stance = holders[0].beliefs.stance(factId)
            if stance in (BELIEVES_TRUE, BELIEVES_FALSE):
                results.append((factId, holders[0].npcId, stance))
    return results


def applyGraphVariant(world, variant):
    if variant == "flat":
        closeness = sum(e.closeness for e in world.socialGraph) / len(world.socialGraph)
        credibility = sum(e.credibility for e in world.socialGraph) / len(world.socialGraph)
        for edge in world.socialGraph:
            edge.closeness, edge.credibility = closeness, credibility
    elif variant == "full_trust":
        for edge in world.socialGraph:
            edge.credibility = 1.0


def measureSpread(world, targets):
    informed = misinformed = aware = total = 0
    for factId, sourceId, sourceStance in targets:
        for npc in world.NPCs.values():
            if npc.npcId == sourceId:
                continue
            total += 1
            stance = npc.beliefs.stance(factId)
            aware += npc.beliefs.knowsAbout(factId)
            informed += stance == sourceStance
            misinformed += stance in (BELIEVES_TRUE, BELIEVES_FALSE) and stance != sourceStance
    return {
        "informed": 100 * informed / total,
        "misinformed": 100 * misinformed / total,
        "aware": 100 * aware / total,
    }


def gossipExperiment(baseWorld):
    targets = privateFacts(baseWorld)
    print(f"Gossip experiment: {len(targets)} private facts, {SEEDS} seeds, {ROUNDS} rounds")
    rows = []
    for variant in ("authored", "flat", "full_trust"):
        totals = {r: {"informed": 0.0, "misinformed": 0.0, "aware": 0.0} for r in range(ROUNDS + 1)}
        for seed in range(SEEDS):
            world = copy.deepcopy(baseWorld)
            applyGraphVariant(world, variant)
            seen = set()
            for r in range(ROUNDS + 1):
                if r > 0:
                    propagateGossip(world, rounds=1, seed=seed * 1000 + r, seenPairs=seen)
                for key, value in measureSpread(world, targets).items():
                    totals[r][key] += value / SEEDS
        for r in range(ROUNDS + 1):
            rows.append({"graph": variant, "round": r, **{k: round(v, 1) for k, v in totals[r].items()}})

    print(f"\n{'graph':<12}{'round':>6}{'informed %':>12}{'misinformed %':>15}{'aware %':>9}")
    for row in rows:
        if row["round"] in (0, 1, 3, ROUNDS):
            print(
                f"{row['graph']:<12}{row['round']:>6}{row['informed']:>12.1f}"
                f"{row['misinformed']:>15.1f}{row['aware']:>9.1f}"
            )
    return rows


SCENARIOS = {
    # hollowPine scenarios
    "sadie": {
        "watch": ["micah_in_study_midnight", "strauss_in_study_midnight"],
        "steps": [("micah_at_poker_until_one", True), ("strauss_left_poker_early", True)],
    },
    "arthur": {
        "watch": ["strauss_killed_dutch", "micah_killed_dutch"],
        "steps": [
            ("strauss_dropped_key_at_stables", True),
            ("strauss_paid_makarov", True),
            ("strauss_in_study_midnight", True),
        ],
    },
    # lebronSecretSauce scenarios
    "lebron": {
        "watch": ["bronny_stole_sauce", "curry_stole_sauce"],
        "steps": [
            ("curry_on_court_warmup", True),
            ("bronny_used_keycard", True),
            ("sauce_in_bronny_duffel", True),
        ],
    },
    "ad": {
        "watch": ["bronny_stole_sauce"],
        "steps": [
            ("weight_room_empty", True),
            ("bronny_used_keycard", True),
            ("sauce_in_bronny_duffel", True),
        ],
    },
}


def scenarioExperiment(baseWorld, reliability=0.9):
    rows = []
    for npcId, scenario in SCENARIOS.items():
        if npcId not in baseWorld.NPCs:
            continue
        npc = copy.deepcopy(baseWorld).NPCs[npcId]
        print(f"\n{npc.name}: evidence told by the player (reliability {reliability})")
        print(f"  {'step':<36}" + "".join(f"{fid:>28}" for fid in scenario["watch"]))

        def record(label):
            probs = [npc.beliefs.probability(fid) for fid in scenario["watch"]]
            print(f"  {label:<36}" + "".join(f"{p:>28.2f}" for p in probs))
            rows.append({
                "npc": npcId,
                "step": label,
                **{fid: round(p, 3) for fid, p in zip(scenario["watch"], probs)},
            })

        record("start")
        for factId, value in scenario["steps"]:
            npc.beliefs.hear(factId, value, reliability, "told:player")
            record(f"+ {factId}")
    return rows


def saveCsv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gossip and belief-update experiments.")
    parser.add_argument("world")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    world = loadWorldFromFile(args.world)
    stem = Path(args.world).stem
    outDir = Path(args.out)
    outDir.mkdir(parents=True, exist_ok=True)

    saveCsv(outDir / f"gossip_{stem}.csv", gossipExperiment(world))
    saveCsv(outDir / f"scenarios_{stem}.csv", scenarioExperiment(world))
    print(f"\nSaved {outDir / f'gossip_{stem}.csv'} and {outDir / f'scenarios_{stem}.csv'}")