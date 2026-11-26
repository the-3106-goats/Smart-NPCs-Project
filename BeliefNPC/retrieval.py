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

def _tokenize(text, removeStopwords=False):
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