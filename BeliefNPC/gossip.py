# gossip.py
# Gossip and belief propagation across the NPC social graph.

import random
from BeliefNPC.beliefs import BELIEVES_FALSE, BELIEVES_TRUE

# This class represents a gossip event where one NPC tells another NPC about a fact, potentially influencing their belief in that fact.
class GossipEvent:
    def __init__(self, speakerId, listenerId, factId, claimedValue, reliability, probBefore, probAfter, distorted):
        self.speakerId = speakerId
        self.listenerId = listenerId
        self.factId = factId
        self.claimedValue = claimedValue
        self.reliability = reliability
        self.probBefore = probBefore
        self.probAfter = probAfter
        self.distorted = distorted

def _candidateFactsFor(speaker, world, skipFacts=None):
    # Return (factId, claimedValue, confidence) candidates a speaker is willing to share

    skipFacts = skipFacts or set()
    candidates = []

    for factId in speaker.beliefs.knownFacts():

        if factId in skipFacts:
            continue

        stance = speaker.beliefs.stance(factId)

        if stance not in (BELIEVES_TRUE, BELIEVES_FALSE):
            continue

        prob = speaker.beliefs.probability(factId)

        # Guard secrets unless the NPC has a cover story to spread instead
        if factId in speaker.secrets:

            if factId in speaker.coverStory:
                candidates.append((factId, speaker.coverStory[factId], max(prob, 1.0 - prob))) # Use the cover story's claimed value and the higher confidence between the true belief and its negation
            continue

        # Skip non-important facts (like background knowledge) to avoid cluttering the gossip network
        tags = set(world.facts[factId].tags or [])

        if "background" in tags:
            continue

        claimedValue = (stance == BELIEVES_TRUE)
        confidence = prob if claimedValue else (1.0 - prob)
        candidates.append((factId, claimedValue, confidence))

    return candidates

def propagateGossip(world, rounds=1, decay=0.85, distortionRate=0.05, seed=None, seenPairs=None):
    # Run 'rounds' of NPC-to-NPC gossip over world.socialGraph and return GossipEvents

    rng = random.Random(seed)
    seenPairs = seenPairs if seenPairs is not None else set()
    events = []

    for _ in range(rounds): # empty underscore because we don't need the loop variable
        for edge in world.socialGraph:

            if rng.random() > edge.closeness:
                continue

            speaker = world.NPCs[edge.speaker]
            listener = world.NPCs[edge.listener]
            alreadyShared = {fid for (spk, lst, fid) in seenPairs if spk == edge.speaker and lst == edge.listener}
            candidates = _candidateFactsFor(speaker, world, skipFacts=alreadyShared)

            if not candidates:
                continue

            factId, claimedValue, speakerConfidence = rng.choice(candidates)
            seenPairs.add((edge.speaker, edge.listener, factId))
            distorted = rng.random() < distortionRate

            if distorted:
                claimedValue = not claimedValue

            # trust 0 -> reliability 0.5 (claim tells me nothing); trust 1 -> reliability 1.0
            reliability = 0.5 + 0.5 * edge.credibility * speakerConfidence * decay
            probBefore = listener.beliefs.probability(factId)
            probAfter = listener.beliefs.hear(
                factId, claimedValue, reliability, source=f"told:{speaker.npcId}"
            )
            events.append(
                GossipEvent(
                    speakerId=speaker.npcId,
                    listenerId=listener.npcId,
                    factId=factId,
                    claimedValue=claimedValue,
                    reliability=reliability,
                    probBefore=probBefore,
                    probAfter=probAfter,
                    distorted=distorted,
                )
            )

    return events # This is used to log the gossip events for analysis or debugging purposes

def format_gossip_event(event: GossipEvent, world) -> str:
    fact_text = world.facts[event.factId].text if event.factId in world.facts else event.factId
    polarity = "true" if event.claimedValue else "false"
    tag = " (distorted)" if event.distorted else ""
    return (
        f"{event.speakerId} told {event.listenerId} that '{fact_text}' is {polarity}{tag} "
        f"[P: {event.probBefore:.2f} -> {event.probAfter:.2f}]."
    )