"""A fake Gemini client for tests, so they run offline without an API key.

Embeddings are bag-of-words vectors: each word adds 1 to a position chosen by
hashing it. Texts that share words get similar vectors, which is enough to
test that retrieval ranks the right chunk first.
"""

import hashlib
import re
from types import SimpleNamespace

DIM = 256
STOPWORDS = {"the", "a", "an", "of", "to", "in", "was", "were", "is", "and", "what", "did", "do", "it", "they"}


def fake_vector(text):
    vector = [0.0] * DIM
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in STOPWORDS:
            continue
        position = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM
        vector[position] += 1.0
    return vector


class FakeModels:
    def __init__(self, replies):
        self.replies = list(replies)
        self.embed_calls = []
        self.generate_calls = []

    def embed_content(self, model, contents, config=None):
        texts = [contents] if isinstance(contents, str) else contents
        self.embed_calls.append({"model": model, "texts": texts, "config": config})
        return SimpleNamespace(embeddings=[SimpleNamespace(values=fake_vector(t)) for t in texts])

    def generate_content(self, model, contents, config=None):
        self.generate_calls.append({"model": model, "contents": contents, "config": config})
        reply = self.replies.pop(0) if self.replies else "fake answer [1]"
        return SimpleNamespace(text=reply)


class FakeClient:
    def __init__(self, replies=()):
        self.models = FakeModels(replies)


class FakeAPIError(Exception):
    def __init__(self, code, message=""):
        super().__init__(f"{code} {message}")
        self.code = code
