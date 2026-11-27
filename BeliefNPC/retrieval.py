# retrieval.py
# Maps player text to world facts using embeddings and cosine similarity.

"""Maps player questions or statements to the closest fact in the given world.
If the highest cosine similarity falls below a threshold, the retriever returns None
so the NPC recognizes it does not have a matching belief."""

import math
import re
from dataclasses import dataclass

# Stop words are common words that are filtered out before processing text.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "his", "in", "is", "it",
    "of", "on", "or", "she", "that", "the", "their", "they", "this", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "with"
    }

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
