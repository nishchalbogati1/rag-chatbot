"""Everything that talks to the Gemini API: client setup, retries, embeddings
and text generation."""

import os
import time

from . import config

# HTTP status codes worth retrying: rate limit (429) and temporary server errors.
RETRYABLE_CODES = {429, 500, 502, 503, 504}


class MissingAPIKeyError(RuntimeError):
    pass


class QuotaExhaustedError(RuntimeError):
    """The daily free-tier quota is used up. Retrying today will not help."""


def make_client():
    """Create a Gemini client, reading the API key from the environment or .env."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise MissingAPIKeyError(
            "No API key found. Create a key at https://aistudio.google.com/apikey, "
            "then put GEMINI_API_KEY=your-key in a .env file in the project folder."
        )

    from google import genai
    return genai.Client()


def with_retries(fn, *args, retries=4, base_delay=2.0, sleep=time.sleep, **kwargs):
    """Call fn(*args, **kwargs), retrying temporary API errors.

    The wait doubles after each failure (2s, 4s, 8s, ...), which gives a busy
    server time to recover. Errors that retrying cannot fix are raised at once.
    """
    for attempt in range(retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as error:
            code = getattr(error, "code", None)

            if code == 429 and "PerDay" in str(error):
                raise QuotaExhaustedError(
                    "The daily free-tier quota for this model is used up. "
                    "Try again tomorrow, or set RAG_CHAT_MODEL to another model."
                ) from error

            if code not in RETRYABLE_CODES or attempt == retries:
                raise

            sleep(base_delay * (2 ** attempt))


def embed_texts(client, texts, task_type):
    """Embed a list of texts and return one vector (list of floats) per text.

    task_type tells the model how the vectors will be used:
    "RETRIEVAL_DOCUMENT" for chunks, "RETRIEVAL_QUERY" for questions.
    """
    vectors = []
    for start in range(0, len(texts), config.EMBED_BATCH_SIZE):
        batch = texts[start:start + config.EMBED_BATCH_SIZE]
        result = with_retries(
            client.models.embed_content,
            model=config.EMBEDDING_MODEL,
            contents=batch,
            config={"task_type": task_type, "output_dimensionality": config.EMBEDDING_DIM},
        )
        # Guard against a silent bug: one vector must come back per text.
        if len(result.embeddings) != len(batch):
            raise RuntimeError(
                f"Sent {len(batch)} texts but got {len(result.embeddings)} embeddings back."
            )
        vectors.extend(list(e.values) for e in result.embeddings)
    return vectors


def generate(client, contents, system_instruction=None, model=config.CHAT_MODEL):
    """Send contents to the chat model and return the reply text."""
    generation_config = {"automatic_function_calling": {"disable": True}}
    if system_instruction:
        generation_config["system_instruction"] = system_instruction

    response = with_retries(
        client.models.generate_content,
        model=model,
        contents=contents,
        config=generation_config,
    )
    return (response.text or "").strip()
