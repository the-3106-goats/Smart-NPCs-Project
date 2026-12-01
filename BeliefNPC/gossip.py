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