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
