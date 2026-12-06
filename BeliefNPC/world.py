# Read a world json file, build the game objects, check for mistakes.

'''A world file will describe: locations the player can move to, facts, NPCs, socialGraphs (gossip), and the solution (killer)'''

import json
import BeliefNPC.beliefs as beliefs
import BeliefNPC.bayes as bayes
from BeliefNPC.beliefs import Belief, BeliefState
from BeliefNPC.bayes import networkFromJSON


class WorldError(ValueError):
    # this object contains the entire list of problems, in a json, useful for debugging purpose.

    def __init__(self, issues):
        self.issues = issues
        super().__init__(f"World has {len(issues)} issues: {issues}")


class Fact:
    def __init__(self, factID, text, subject, predicate, obj, truth, tags):
        self.factID = factID
        self.text = text
        self.subject = subject
        self.predicate = predicate
        self.obj = obj
        self.truth = truth
        self.tags = tags


class Location:
    def __init__(self, locationID, name, description, connections):
        self.locationID = locationID
        self.name = name
        self.description = description
        self.connections = connections


class Unlock:
    # Facts an npc shares only after a certain number of required facts are known.
    def __init__(self, required, reveals, minRequired):
        self.required = required
        self.reveals = reveals
        self.minRequired = minRequired


class NPC:
    def __init__(self, npcId, name, role, location, persona, beliefs,
                 secrets, coverStory, unlocks, initialTrust):
        self.npcId = npcId
        self.name = name
        self.role = role
        self.location = location
        self.persona = persona
        self.beliefs = beliefs
        self.secrets = secrets
        self.coverStory = coverStory
        self.unlocks = unlocks
        self.initialTrust = initialTrust


class SocialEdge:
    def __init__(self, speaker, listener, closeness, credibility):
        self.speaker = speaker
        self.listener = listener
        self.closeness = closeness
        self.credibility = credibility

    # When a speaker share gossip to a listener.
    # closeness is chance per gossip iteration that a speaker shares gossip
    # credibility is how much listener trusts speaker's word.


class World:
    def __init__(self, worldID, title, premise, playerStart, locations, facts, NPCs, socialGraph, solution):
        self.worldID = worldID
        self.title = title
        self.premise = premise
        self.playerStart = playerStart
        self.locations = locations
        self.facts = facts
        self.NPCs = NPCs
        self.socialGraph = socialGraph
        self.solution = solution

    def npcsAt(self, locationID):
        return [npc for npc in self.NPCs.values() if npc.location == locationID]

    def listenersOf(self, npcID):
        return [edge for edge in self.socialGraph if edge.speaker == npcID]

    def factsRegarding(self, entity):
        return [fact for fact in self.facts.values() if entity in (fact.subject, fact.obj)]


def loadWorldFromFile(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return buildWorldFromData(data)


def buildWorldFromData(data):
    problems = []

    facts = loadFacts(data, problems)
    locations = loadLocations(data, problems)

    NPCS = {}

    for raw in data.get("npcs", []):
        npc = loadNPC(raw, facts, locations, problems)

        if npc.npcId in NPCS:
            problems.append(f"Duplicate NPC ID: {npc.npcId}")

        NPCS[npc.npcId] = npc

    socialGraph = loadSocialGraph(data, NPCS, problems)

    solution = data.get("solution")
    if not isinstance(solution, dict):
        problems.append("World is missing a valid 'solution' object")
    else:
        if solution.get("culprit") not in NPCS:
            problems.append(f"Solution culprit {solution.get('culprit')} is not a valid NPC ID")

        checkFactIds("solution", [solution.get("culpritFact")] + solution.get("keyEvidence", []),
                     facts, problems)

    if data.get("playerStart") not in locations:
        problems.append(f"Player start location {data.get('playerStart')} is not a valid location ID")

    if problems:
        raise WorldError(problems)

    return World(data["worldID"], data["title"], data["premise"], data["playerStart"],
                 locations, facts, NPCS, socialGraph, solution)


def checkFactIds(owner, factIDs, facts, problems):
    for factID in factIDs:
        if factID not in facts:
            problems.append(f"{owner} references unknown fact ID: {factID}")


def loadFacts(data, problems):
    facts = {}

    for raw in data.get("facts", []):
        if raw["id"] in facts:
            problems.append(f"Duplicate fact ID: {raw['id']}")

        facts[raw["id"]] = Fact(raw["id"], raw["text"], raw.get("subject"), raw.get("predicate"),
                               raw.get("object"), raw.get("truth"), raw.get("tags", []))

    return facts


def loadLocations(data, problems):
    locations = {}

    for raw in data.get("locations", []):
        locations[raw["id"]] = Location(raw["id"], raw["name"], raw.get("description", ""),
                                        raw.get("connections", []))

    for location in locations.values():
        for connection in location.connections:
            if connection not in locations:
                problems.append(f"Location {location.locationID} has unknown connection: {connection}")

            elif location.locationID not in locations[connection].connections:
                problems.append(f"Location {location.locationID} has connection to {connection}, "
                                f"but {connection} does not have a reciprocal connection")

    return locations


def loadNPC(raw, facts, locations, problems):
    npcId = raw["id"]
    owner = f"NPC {npcId}"

    if raw.get("location") not in locations:
        problems.append(f"{owner} has unknown location: {raw.get('location')}")

    rawBeliefs = raw.get("beliefs", [])
    secrets = set(raw.get("secrets", []))
    coverStory = raw.get("coverStory", {})
    checkFactIds(owner, [belief["factId"] for belief in rawBeliefs], facts, problems)
    checkFactIds(f"{owner} secrets", secrets, facts, problems)
    checkFactIds(f"{owner} coverStory", coverStory, facts, problems)

    unlocks = []

    for unlock in raw.get("unlocks", []):
        required = unlock.get("required", [])
        reveals = unlock.get("reveals", [])
        minRequired = unlock.get("minRequired", len(required))
        checkFactIds(f"{owner} unlocks", required + reveals, facts, problems)

        if not 1 <= minRequired <= len(required):
            problems.append(f"{owner} unlocks has invalid minRequired: {minRequired}")

        unlocks.append(Unlock(required, reveals, minRequired))

    network = None
    evidence = {}

    if "bayesianNetwork" in raw:
        checkFactIds(f"{owner} bayesianNetwork", [node["id"] for node in raw["bayesianNetwork"]["nodes"]], facts, problems)

        evidence = raw["bayesianNetwork"].get("evidence", {})

        try:
            network = bayes.networkFromJSON(raw["bayesianNetwork"])
        except (ValueError, KeyError) as e:
            problems.append(f"{owner} bayesianNetwork error: {e}")

    try:
        beliefList = [Belief(belief["factId"], belief["probability"], belief["source"]) for belief in rawBeliefs]
        beliefs = BeliefState(beliefList, network, evidence)

    except ValueError as e:
        problems.append(f"{owner} beliefs error: {e}")
        beliefs = BeliefState()

    for secret in secrets:
        if not beliefs.knowsAbout(secret):
            problems.append(f"{owner} has secret {secret} but does not know about it in beliefs")

    return NPC(npcId, raw.get("name", ""), raw.get("role", ""), raw.get("location"), raw.get("persona", ""),
               beliefs, secrets, coverStory, unlocks, raw.get("initialTrust", 0.5))


def loadSocialGraph(data, NPCS, problems):
    edges = []

    for raw in data.get("socialGraph", []):
        for end in ["speaker", "listener"]:
            if raw.get(end) not in NPCS:
                problems.append(f"Social graph edge has unknown {end}: {raw.get(end)}")

        for key in ["closeness", "credibility"]:
            if not 0 <= raw.get(key, 0) <= 1:
                problems.append(f"Social graph edge {raw.get('speaker')}->{raw.get('listener')} has invalid {key}: {raw.get(key)}")

        edges.append(SocialEdge(raw.get("speaker"), raw.get("listener"), raw.get("closeness"), raw.get("credibility")))

    return edges