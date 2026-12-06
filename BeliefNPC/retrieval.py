# retrieval.py
# Maps player text to world facts using embeddings and cosine similarity.

"""Maps player questions or statements to the closest fact in the given world.
If the highest cosine similarity falls below a threshold, the retriever returns None
so the NPC recognizes it does not have a matching belief."""

import math
import re


# Stop words are common words that are filtered out before processing text.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "his", "in", "is", "it",
    "of", "on", "or", "she", "that", "the", "their", "they", "this", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "with"
    }

LISTENER_PHRASES = re.compile(
    r"\b(do|did|would|can|could) you (know|think|remember|tell me|recall)( if| whether| that)?\b"
    r"|\bhave you (heard|seen)( if| whether| that)?\b"
    r"|\btell me( honestly)?\b",
    re.IGNORECASE)

def tokenize(text, removeStopwords=False):
    # Replace punctuation with spaces so "Bob's study?" becomes ["bob", "s", "study"]

    cleaned = "".join(character if character.isalnum() else " " for character in text.lower()) # Removes punctuation and converts to lowercase
    tokens = cleaned.split()

    if removeStopwords:
        return [t for t in tokens if t not in STOPWORDS]
    
    return tokens # Returns a list of tokens (words) from the input text, optionally removing stopwords.

def cosineSimilarity(vecA, vecB):
    # Compute cosine similarity between two numeric vectors

    dot = sum(a * b for a, b in zip(vecA, vecB))
    normA = math.sqrt(sum(a * a for a in vecA))
    normB = math.sqrt(sum(b * b for b in vecB))

    if normA == 0.0 or normB == 0.0:
        return 0.0
    
    return dot / (normA * normB)

def resolvePronouns(question, npcName):
    question = LISTENER_PHRASES.sub(" ", question)
    question = re.sub(r"\byour\b", npcName + "'s", question, flags=re.IGNORECASE)
    return re.sub(r"\byou\b", npcName, question, flags=re.IGNORECASE)

def removePronouns(question):
    question = LISTENER_PHRASES.sub(" ", question)
    return re.sub(r"\b(you|your|yours|yourself)\b", " ", question, flags=re.IGNORECASE)

class RetrievalMatch:
    # Represents a match between a player input and a world fact, with the similarity score.
    def __init__(self, fact, score):
        self.fact = fact
        self.score = score

class TfidfEmbedder:
    # A simple TF-IDF embedder that converts text into numeric vectors based on the word frequency and inverse document frequency.

    def __init__(self):
        self.vocab = {}
        self.idf = []

    def fit(self, texts):
        # Makes a vocabulary and computes IDF values for the given texts.

        docCount = len(texts)
        df = {}

        for text in texts:
            
            for token in set(tokenize(text, removeStopwords=True)):
                df[token] = df.get(token, 0) + 1

        self.vocab = {token: idx for idx, token in enumerate(sorted(df))}
        self.idf = [
            math.log((1 + docCount) / (1 + df[token])) + 1.0
            for token in sorted(df)
        ]
        
    def embed(self, texts):
        # Converts a list of texts into TF-IDF vectors based on the fitted vocabulary and IDF values.

        if not self.vocab:
            raise ValueError("TfidfEmbedder must be fitted before calling embed()")
        
        vectors = []
        vocabSize = len(self.vocab)

        for text in texts:
            vec = [0.0] * vocabSize
            tokens = tokenize(text, removeStopwords=True)

            if not tokens:
                vectors.append(vec)
                continue

            counts = {}

            for token in tokens:

                if token in self.vocab:
                    counts[token] = counts.get(token, 0) + 1

            for token, count in counts.items():
                idx = self.vocab[token]
                tf = count / len(tokens)
                vec[idx] = tf * self.idf[idx]

            vectors.append(vec)

        return vectors # Returns a list of TF-IDF vectors that represent the input texts.
    
    def fitTransform(self, texts):
        self.fit(texts)

        return self.embed(texts) # Returns the TF-IDF vectors for the input texts after fitting the embedder.

class SentenceTransformerEmbedder:
    # Uses a pre-trained SentenceTransformer model to convert text into dense vector embeddings.

    def __init__(self, modelName="all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer

        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for SentenceTransformerEmbedder. "
                "Install it with: pip install sentence-transformers"
            ) from exc
        self.model = SentenceTransformer(modelName)

    def embed(self, texts):
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return [list(map(float, vec)) for vec in embeddings]
    
class FactRetriever:
    # Retrieves the most relevant facts from a collection based on a query, using embeddings and cosine similarity.

    def __init__(self, facts, embedder=None, threshold=0.25):
        if isinstance(facts, dict):
            self.facts = list(facts.values())

        else:
            self.facts = list(facts)

        if not self.facts:
            raise ValueError("FactRetriever requires at least one Fact")
        
        self.embedder = embedder or TfidfEmbedder()
        self.threshold = threshold
        self.contentThreshold = 0.25
        factTexts = [fact.text for fact in self.facts]

        if hasattr(self.embedder, "fitTransform"):
            self.factVectors = self.embedder.fitTransform(factTexts)

        else:
            self.factVectors = self.embedder.embed(factTexts)

    def retrieve(self, query, topK=3, threshold=None):
        # Retrieve the top K facts that match the query above the threshold, sorted by similarity score.

        if not query or not query.strip():
            return []
        
        cutoff = self.threshold if threshold is None else threshold
        queryVec = self.embedder.embed([query])[0]
        scored = []

        for fact, factVec in zip(self.facts, self.factVectors):
            score = cosineSimilarity(queryVec, factVec)

            if score >= cutoff:
                scored.append(RetrievalMatch(fact=fact, score=score))

        scored.sort(key=lambda match: match.score, reverse=True)

        return scored[:topK]
    
    def matchFact(self, query, threshold=None):
        # Returns the single best matching fact for the query, or None if no match exceeds the threshold.
        matches = self.retrieve(query, topK=1, threshold=threshold)

        if matches:
            return matches[0] # The first match is the best match since the list is sorted by score.
        else:
            return None

    def matchFactForNpc(self, query, beliefState, margin=0.08, threshold=None, contentQuery=None):
        
        matches = self.retrieve(query, topK=5, threshold=threshold)

        if not matches:
            return None

        best = matches[0]
        nearTies = [m for m in matches if m.score >= best.score - margin]
        chosen = best

        for match in nearTies:
            if beliefState.knowsAbout(match.fact.factID):
                chosen = match
                break

        return chosen if self.passesContentCheck(chosen, contentQuery) else None

    def passesContentCheck(self, match, contentQuery):
        if match is None or contentQuery is None or self.contentThreshold is None:
            return match is not None
        vector = self.embedder.embed([contentQuery])[0]
        index = self.facts.index(match.fact)
        return cosineSimilarity(vector, self.factVectors[index]) >= self.contentThreshold

    def shortNameFor(self, npcName):
        parts = re.findall(r"[A-Za-z]+", npcName)
        if not parts:
            return npcName
        counts = {part: sum(part.lower() in tokenize(fact.text) for fact in self.facts) for part in parts}
        return max(parts, key=lambda part: counts[part])

def makeDefaultRetriever(facts, threshold=None):
    # Sentence embeddings if the model can load; otherwise TF-IDF so the game still runs offline.
    try:
        return FactRetriever(facts, embedder=SentenceTransformerEmbedder(),
                             threshold=0.4 if threshold is None else threshold)
    except Exception:
        return FactRetriever(facts, threshold=0.25 if threshold is None else threshold)