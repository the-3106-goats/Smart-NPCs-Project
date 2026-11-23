#Bayesian network for NPC beliefs.
# Each NPC has a belief that is a true or false fact. E.g. Micah was sleeping at the time of murder

''' Each NPC has it's own small network of around 10 nodes, representing their beliefs.
We can do inference via enumeration due to the small size of each network in our use case.

There are two kinds of evidence for our Bayesian networks: 
Hard Evidence: The NPC saw, heard, or experienced it. Hence fixed to true or false
Observational Evidence: The NPC observed it indirectly, e.g. through a rumour. The NPC will only trust them
partially. And there will be a certain amount of noise associated with this type of evidence.'''

import itertools

MAX_NODES_PER_NPC = 20

# A node is a true/false fact in bayesian network
# Its parent nodes are a list of facts that influence it.
# Conditional probability table (Given every combination of true/false for parent nodes, 
# what is the probability of this node being true?)
class Node:

    def __init__(self, nodeID, parents, cpt):
        self.id = nodeID
        self.parents = parents
        self.cpt = cpt

    def probability(self, value, parentAssignments):
        #P(this node == value | its parents' assigned values)
        parent_values = tuple(parentAssignments[parent] for parent in self.parents)
        probability_true = self.cpt[parent_values]
        return probability_true if value else 1 - probability_true

def reportLikelihood(claim, reliability):
    if claim:
        return (reliability, 1 - reliability)

    return (1 - reliability, reliability)

class BayesianNetwork:

    def __init__(self, nodes):
        self.nodes = {}
        for node in nodes:
            if node.id in self.nodes:
                raise ValueError(f"Duplicate node ID: {node.id}")
            self.nodes[node.id] = node

        if len(self.nodes) > MAX_NODES_PER_NPC:
            raise ValueError(f"Exceeded maximum number of nodes per NPC: {MAX_NODES_PER_NPC}")

        self.checkCPT()
        self.checkAcyclic()

    def checkCPT(self):
            for node in self.nodes.values():
                for parent in node.parents:
                    if parent not in self.nodes:
                        raise ValueError(f"Parent node {parent} not found in the network for node {node.id}")

                rowsNeeded= set(itertools.product([True, False], repeat=len(node.parents)))
                if set(node.cpt.keys()) != rowsNeeded:
                    raise ValueError(f"CPT for node {node.id} does not cover all combinations of parent values")

                for probability in node.cpt.values():
                    if not (0 <= probability <= 1):
                        raise ValueError(f"Invalid probability {probability} in CPT for node {node.id}")

    def checkAcyclic(self):
            explored = set()
            while len(explored) < len(self.nodes):
                readyForAddition = [nodeID for nodeID, node in self.nodes.items()
                                    if nodeID not in explored and 
                                    all(parent in explored for parent in node.parents)]

                if not readyForAddition:
                    raise ValueError("The Bayesian network has cycles or disconnected components")

                explored.update(readyForAddition)

    def jointProbability(self, assignments):
            probability = 1.0

            for node in self.nodes.values():
                probability *= node.probability(assignments[node.id], assignments)

            return probability

    def posteriors(self, evidence = None, softEvidence = None):
        # P(Node is true | evidence) for each node in the network
        # Evidence: dictionary {nodeId: True/False}
        # SoftEvidence: {nodeId: (probabilityTrue, probabilityFalse)}

        evidence = evidence or {}
        softEvidence = softEvidence or {}

        for nodeId in list(evidence) + [s[0] for s in softEvidence]:
            if nodeId not in self.nodes:
                raise ValueError(f"Evidence refers to unknown node {nodeId}")

        unknownNodes = [nodeID for nodeID in self.nodes if nodeID not in evidence]
        trueWeights = {nodeID: 0.0 for nodeID in self.nodes}

        totalWeight = 0.0

        for values in itertools.product([True, False], repeat=len(unknownNodes)):
            assignments = dict(evidence)
            assignments.update(zip(unknownNodes, values))

            weight = self.jointProbability(assignments)
            

            for nodeID, likelihoodTrue, likelihoodFalse in softEvidence:
                weight *= likelihoodTrue if assignments[nodeID] else likelihoodFalse

            totalWeight += weight

            for nodeID, value in assignments.items():
                if value:
                    trueWeights[nodeID] += weight

        if totalWeight == 0:
            raise ValueError("Total weight is zero, possibly due to conflicting evidence")

        return {nodeID: trueWeights[nodeID] / totalWeight for nodeID in self.nodes}

    def query(self, nodeID, evidence = None, softEvidence = None):
            return self.posteriors(evidence, softEvidence)[nodeID]

def networkFromJSON(jsonData):
    # Build network from json file format
    # Each CPT key lists the parent values in order of parents, followed by child value. (TF, TT, FT, FF)

    nodes = []

    for raw in jsonData["nodes"]:
        parents = raw.get("parents", [])
        if "prior" in raw:
            cpt = {(): raw["prior"]}

        else:
            cpt = {}
            for key, probaility in raw["cpt"].items():
                if len(key) != len(parents) or any(child not in "TF" for child in key):
                    raise ValueError(f"Invalid CPT key {key} for node {raw['id']} with parents {parents}")
                cpt[tuple(child == "T" for child in key)] = probaility

        nodes.append(Node(raw["id"], parents, cpt))

    return BayesianNetwork(nodes)



        

    
