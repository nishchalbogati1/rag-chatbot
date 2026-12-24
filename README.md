# Chat With Your Documents

A retrieval-augmented generation (RAG) chatbot that answers questions about your own documents (PDF, TXT, Markdown) using Google's Gemini API.

It is built **without a RAG framework**, such as LangChain or a vector database, so every stage of the pipeline is visible in the code: chunking, embeddings, cosine-similarity search, query rewriting and grounded generation.

## Features

- **Answers grounded in your documents.** The model may only use the retrieved passages, and it cites them by number.
- **Honest about gaps.** It marks inferences as inferences, and it says so when the documents don't cover a question.
- **Understands follow-up questions.** "What did *she* cook?" is rewritten into a standalone question before searching.
- **PDF, TXT and Markdown support,** with page numbers in the citations.
- **Embedding cache.** An unchanged document is never embedded twice.
- **Handles API errors.** Temporary errors (503, rate limits) are retried with exponential backoff. A used-up daily quota produces a clear message instead of a crash.
- **Two interfaces:** a terminal chat and a Streamlit web app.
- **Offline test suite.** It runs with a fake Gemini client, so it needs no API key.

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (once per document)"]
        A[Load PDF / TXT] --> B[Split into sentences] --> C[Group into chunks] --> D[Embed chunks] --> E[(Cache on disk)]
    end
    subgraph Question["Every question"]
        Q[User question] --> R[Rewrite follow-up<br/>using history] --> S[Embed question] --> T[Cosine similarity<br/>vs every chunk] --> U[Top-k chunks] --> V[Grounded prompt] --> W[Gemini answer<br/>with citations]
    end
    E --> T
```

| Stage | File | What happens |
|---|---|---|
| Loading | `rag/loaders.py` | PDFs are read page by page, so citations can include page numbers. |
| Sentence splitting | `rag/chunking.py` | Text is split at sentence ends, without splitting at abbreviations (`Dr.`, `e.g.`) or initials. |
| Chunking | `rag/chunking.py` | Whole sentences are grouped until a word target (default 120) is reached. A sentence is never cut in half, and one sentence overlaps between neighbouring chunks, so ideas that cross a boundary stay intact. |
| Embedding | `rag/gemini.py` | Chunks are embedded in batches with `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` task type, 768 dimensions). |
| Caching | `rag/index.py` | Vectors are saved as JSON under a hash of the chunk texts and model settings, so changing the document or settings triggers re-embedding automatically. |
| Query rewriting | `rag/chat.py` | Follow-ups are rewritten into standalone questions using the recent conversation. The first question skips this step to save an API call. |
| Retrieval | `rag/index.py`, `rag/similarity.py` | The question is embedded (`RETRIEVAL_QUERY`) and compared with every chunk using a hand-written cosine similarity function. |
| Generation | `rag/chat.py` | The top chunks are numbered and sent with the question and recent history. The system instruction defines three cases: answer directly, answer from clues while flagging the inference, or give a fixed fallback. |

## Design decisions

- **Cosine similarity instead of Euclidean distance.** Long and short chunks on the same topic have vectors of different lengths but similar directions. Cosine similarity compares only direction.
- **Rewrite before retrieval, not after.** The retriever only sees the text it is given. "What were they talking about?" contains nothing that identifies "they", so history has to be applied before searching.
- **History stores only questions and answers.** Retrieved chunks are used for one turn and then discarded, which keeps each request small as the conversation grows.
- **Explicit cases for missing answers.** A prompt that is too strict refuses answerable questions, and one that is too loose hallucinates. Hallucination is the more dangerous failure, because users can't see it. The prompt therefore allows clearly labelled inference, but never outside knowledge.
- **Fail loudly on silent bugs.** Mismatched vector lengths and a missing embedding in a batch raise errors instead of producing wrong but plausible results.

## Setup

Requires Python 3.10 or newer and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/nishchalbogati1/rag-chatbot.git
cd rag-chatbot

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

Create a file named `.env` in the project folder and add your key:

```
GEMINI_API_KEY=your-key-here
```

## Usage

**Web app**

```bash
streamlit run app.py
```

Upload documents and click **Build index**, or click **Try the sample document**. Open *Settings* to change the chunk size, overlap and number of retrieved chunks, or to show retrieval scores.

**Terminal**

```bash
python cli.py examples/evening_in_the_village.txt --debug
```

An example session (the model's exact wording varies between runs):

```
You: Who cooked dinner near the river?
Assistant: Maya's grandmother cooked dinner over a wood fire in the house nearest the river [1].

You: What did she cook?
[rewritten] What did Maya's grandmother cook for dinner?
Assistant: Lentil soup and flatbread [1].

You: What was the name of the village?
Assistant: The documents don't contain an answer to this question.
```

`--debug` shows the rewritten question and the similarity score of each retrieved chunk. `/reset` clears the conversation.

## Tests

```bash
python -m pytest
```

The tests use a fake Gemini client with bag-of-words embeddings. They cover sentence splitting, chunking (no lost text, overlap, oversized sentences), cosine similarity edge cases, retries and quota handling, batching, caching, query rewriting and prompt construction.

## Configuration

Settings are in `rag/config.py`. The main ones can be overridden in `.env`:

| Variable | Default |
|---|---|
| `RAG_CHAT_MODEL` | `gemini-3.6-flash` |
| `RAG_EMBEDDING_MODEL` | `gemini-embedding-001` |
| `RAG_EMBEDDING_DIM` | `768` |
| `RAG_CACHE_DIR` | `.rag_cache` |

On the free tier, each question uses one chat request, plus one more for a follow-up rewrite. If you reach the daily limit, set `RAG_CHAT_MODEL` to another model, since quotas are counted per model.

## Limitations and next steps

- Search compares the question with every chunk, which is fine for a few thousand chunks. A larger collection would need an approximate nearest-neighbour index or a vector database.
- Scanned PDFs need OCR first.
- Next steps: hybrid keyword and vector search, reranking, and an evaluation set that measures retrieval hit rate and answer quality.

## About this project

I built the core pipeline (chunking, cosine similarity, retrieval and grounded prompting) step by step while learning RAG. This extended version was developed with AI assistance.
