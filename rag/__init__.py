"""Chat with your documents: a retrieval-augmented generation (RAG) chatbot
built on the Gemini API, without a RAG framework."""

from .chat import Answer, ChatSession
from .chunking import Chunk, chunk_pages, split_sentences
from .index import VectorIndex
from .loaders import load_bytes, load_file

__all__ = [
    "Answer", "ChatSession", "Chunk", "VectorIndex",
    "chunk_pages", "split_sentences", "load_bytes", "load_file",
]
