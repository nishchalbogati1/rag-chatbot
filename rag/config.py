"""Settings for the RAG chatbot.

Values can be overridden with environment variables (for example in a .env
file), so you can switch models without editing code.
"""

import os

# Models
CHAT_MODEL = os.getenv("RAG_CHAT_MODEL", "gemini-3.6-flash")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "gemini-embedding-001")

# gemini-embedding-001 returns 3072 numbers per text by default. It also
# supports shorter vectors (768 or 1536), which keeps the cache file small
# with little loss in retrieval quality.
EMBEDDING_DIM = int(os.getenv("RAG_EMBEDDING_DIM", "768"))

# The API accepts at most this many texts in one embedding request.
EMBED_BATCH_SIZE = 100

# Chunking
CHUNK_TARGET_WORDS = 120
CHUNK_OVERLAP_SENTENCES = 1

# Retrieval
TOP_K = 4

# How many previous question/answer pairs are sent along with a new question.
HISTORY_TURNS = 3

# Where embeddings are saved so unchanged documents are not embedded again.
CACHE_DIR = os.getenv("RAG_CACHE_DIR", ".rag_cache")

# What the model says when the documents contain nothing relevant.
FALLBACK_ANSWER = "The documents don't contain an answer to this question."
