#Investigate NPC beliefs from a command line
'''
E.g.
python -m BeliefNPC.explore worlds/hollow_pine.json --npc sadie --tell micah_at_poker_until_one=true@0.9

--tell FACT=VALUE@RELIABILITY pretends the player told the NPC that FACT is
true/false, from a source with that reliability, and shows how every belief changed.
You can repeat --tell to give several pieces of evidence in order.'''

import argparse
import sys

import BeliefNPC.beliefs
import BeliefNPC.world
from BeliefNPC.beliefs import BELIEVES_TRUE, BELIEVES_FALSE

def parseTell(tellOrder):
    #Turn "fact_id=true@0.6" into ("fact_id", True, 0.6)
    try:
        factID, remaining = tellOrder.split("=")
        value, reliability = remaining.split("@")
        boolVal = value.lower() in ("true", "t", "yes", "1")
        return factID, boolVal, float(reliability)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid --tell argument: {tellOrder}. Must be in the form FACT=VALUE@RELIABILITY, e.g. micah_at_poker_until_one=true@0.9")

def printSummary(world):
    trueCount = sum(1 for fact in world.facts.values() if fact.truth is True)
    print(world.title)
    print(world.premise)
    print(f"\n{len(world.locations)} locations, {len(world.facts)} facts "
          f"({trueCount} true, {len(world.facts) - trueCount} false), "
          f"{len(world.NPCs)} NPCs, {len(world.socialGraph)} social edges\n")

    for npc in world.NPCs.values():
        networkSize = len(npc.beliefs.network.nodes) if npc.beliefs.network else 0
        print(f"  {npc.npcId:<9} {npc.name:<26} {len(npc.beliefs.knownFacts()):>3} beliefs, "
              f"{networkSize} network nodes, {len(npc.secrets)} secrets")

def printBeliefs(world, npc, before = None):
    print(f"\n{npc.name} ({npc.role}): {len(npc.beliefs.knownFacts())} beliefs")
    print(f"{'fact':<34} {'P(true)':>7} {'change':>7}  {'stance':<15} {'source':<13} truth  notes")
    print("-" * 105)

    factIds = sorted(npc.beliefs.knownFacts(), key=lambda f: -npc.beliefs.probability(f))

    for factId in factIds:
            p = npc.beliefs.probability(factId)
            stance = npc.beliefs.stance(factId)
            truth = world.facts[factId].truth

            change = ""
            if before is not None:
                difference = p - before.get(factId, 0.5)
                if abs(difference) > 0.005:
                    change = f"{difference:+.2f}"

            notes = []
            if factId in npc.secrets:
                notes.append("SECRET")
            if factId in npc.coverStory:
                notes.append("LIES:" + ("T" if npc.coverStory[factId] else "F"))
            if npc.beliefs.inNetwork(factId):
                notes.append("BN")
            if (stance == BELIEVES_TRUE and not truth) or (stance == BELIEVES_FALSE and truth):
                notes.append("WRONG")

            print(f"{factId:<34} {p:>7.2f} {change:>7}  {stance:<15} {npc.beliefs.source(factId):<13} "
                f"{'T' if truth else 'F':^5}  {' '.join(notes)}")

def main():
    parser = argparse.ArgumentParser(description="Inspect NPC beliefs in a world file.")
    parser.add_argument("world", help="path to a world JSON file")
    parser.add_argument("--npc", help="id of the NPC to inspect, e.g. sadie")
    parser.add_argument("--tell", type=parseTell, action="append", default=[],
                        metavar="FACT=VALUE@RELIABILITY", help="tell the NPC something (repeatable)")
    args = parser.parse_args()

    world = BeliefNPC.world.loadWorldFromFile(args.world)

    if args.npc is None:
        printSummary(world)
        return
    if args.npc not in world.NPCs:
        sys.exit(f"unknown NPC '{args.npc}'. Choose from: {', '.join(world.NPCs)}")

    npc = world.NPCs[args.npc]
    if not args.tell:
        printBeliefs(world, npc)
        return

    before = npc.beliefs.snapshot()
    for factId, value, reliability in args.tell:
        if factId not in world.facts:
            sys.exit(f"unknown fact '{factId}'")
        npc.beliefs.hear(factId, value, reliability, "told:player")
        print(f'Player tells {npc.name}: "{world.facts[factId].text}" is {value} '
              f"(reliability {reliability})")
    printBeliefs(world, npc, before)


if __name__ == "__main__":
    main()

            


