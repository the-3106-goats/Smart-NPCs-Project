# The view of the world for a single NPC.

'''A belief is classified as the probability that a fact is true.
A belief can either be explicit, i.e a single stored probability, or 
it can come from a bayesian network, i.e facts that depend on other facts, 
or recalucated from other beliefs.'''

'''If a fact is neither, the NPC has no belief about it, and there are specific thresholds for belief, denial, and uncertainty.'''

import BeliefNPC.bayes as bayes

BELIEF_THRESHOLD = 0.75

MIN_RELIABILITY = 0.01
MAX_RELIABILITY = 0.99

BELIEVES_TRUE = "believesTrue"
BELIEVES_FALSE = "believesFalse"
UNSURE = "unsure"
UNKNOWN = "unknown"

class Belief:
    '''A fact source can be: Witnessed, inferred, rumoured, or common knowledge, or told by another NPC.'''

    def __init__(self, factId, probability, source):
        if not 0 <= probability <= 1:
            raise ValueError(f"Probability must be between 0 and 1, got {probability}")

        self.factId = factId
        self.probability = probability
        self.source = source

def stanceOn(probability):
    if probability == None:
        return UNKNOWN
    if probability >= BELIEF_THRESHOLD:
        return BELIEVES_TRUE
    if probability <= 1 - BELIEF_THRESHOLD:
        return BELIEVES_FALSE
    return UNSURE

class BeliefState:

    def __init__(self, beliefs = None, network = None, evidence = None):

        self.beliefs = {}

        for belief in beliefs or []:
            if belief.factId in self.beliefs:
                raise ValueError(f"Duplicate belief for fact ID: {belief.factId}")
            self.beliefs[belief.factId] = belief

        self.network = network
        self.evidence = dict(evidence or {})

        self.softEvidence = []
        self.networkSources = {}
        self.cachedposteriors = None

        if network is None:
            if self.evidence:
                raise ValueError("Evidence provided without a Bayesian network")
            return

        overlap = set(self.beliefs) & set(network.nodes)

        if overlap:
            raise ValueError(f"Beliefs and network nodes overlap: {overlap}")

        for factID in network.nodes:
            self.networkSources[factID] = "witnessed" if factID in self.evidence else "inferred"


        self.posteriors()

    def posteriors(self):
        if self.network is None:
            return {}
        if self.cachedposteriors is None:
            self.cachedposteriors = self.network.posteriors(self.evidence, self.softEvidence)

        return self.cachedposteriors

    def inNetwork(self, factId):
        return self.network is not None and factId in self.network.nodes

    def knowsAbout(self, factId):
        return factId in self.beliefs or self.inNetwork(factId)

    def knownFacts(self):
        facts = list(self.beliefs)

        if self.network is not None:
            facts += list(self.network.nodes)

        return facts

    def probability(self, factID):
        if self.inNetwork(factID):
            return self.posteriors()[factID]

        if factID in self.beliefs:
            return self.beliefs[factID].probability

        return None

    def stance(self, factID):
        return stanceOn(self.probability(factID))

    def source(self, factID):
        if self.inNetwork(factID):
            return self.networkSources[factID]

        if factID in self.beliefs:
            return self.beliefs[factID].source

        return None

    def snapshot(self):
        result = {factID: belief.probability for factID, belief in self.beliefs.items()}
        result.update(self.posteriors())
        return result

    def observe(self, factID, value):
        if self.inNetwork(factID):
            self.evidence[factID] = value
            self.cachedposteriors = None
            self.networkSources[factID] = "witnessed"
        else:
            self.beliefs[factID] = Belief(factID, 1.0 if value else 0.0, "witnessed")

    def hear(self, factID, claimedValue, reliability, source):
        reliability = min(max(reliability, MIN_RELIABILITY), MAX_RELIABILITY)
        likelihood_true, likelihood_false = bayes.reportLikelihood(claimedValue, reliability)

        if self.inNetwork(factID):
            if factID not in self.evidence:
                self.softEvidence.append((factID, likelihood_true, likelihood_false))
                self.cachedposteriors = None
            return self.posteriors()[factID]

        oldBelief = self.beliefs.get(factID)
        prior = oldBelief.probability if oldBelief else 0.5

        evidenceProbability = prior * likelihood_true + (1 - prior) * likelihood_false
        if evidenceProbability == 0:
            posterior = prior
        else:
            posterior = (prior * likelihood_true) / evidenceProbability

        if oldBelief is not None and oldBelief.source == 'witnessed':
            source = "witnessed"

        self.beliefs[factID] = Belief(factID, posterior, source)

        return posterior
    