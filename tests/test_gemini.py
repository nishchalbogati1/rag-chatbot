import pytest

from rag import config
from rag.gemini import QuotaExhaustedError, embed_texts, generate, with_retries
from tests.fakes import FakeAPIError, FakeClient


def test_retries_server_errors_then_succeeds():
    attempts = []
    waits = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise FakeAPIError(503, "UNAVAILABLE")
        return "ok"

    assert with_retries(flaky, sleep=waits.append) == "ok"
    assert len(attempts) == 3
    assert waits == [2.0, 4.0]   # the wait doubles each time


def test_gives_up_after_max_retries():
    def always_busy():
        raise FakeAPIError(503)

    with pytest.raises(FakeAPIError):
        with_retries(always_busy, retries=2, sleep=lambda _: None)


def test_does_not_retry_bad_requests():
    attempts = []

    def bad_request():
        attempts.append(1)
        raise FakeAPIError(400, "INVALID_ARGUMENT")

    with pytest.raises(FakeAPIError):
        with_retries(bad_request, sleep=lambda _: None)
    assert len(attempts) == 1


def test_daily_quota_is_not_retried():
    def quota():
        raise FakeAPIError(429, "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    with pytest.raises(QuotaExhaustedError):
        with_retries(quota, sleep=lambda _: None)


def test_embed_texts_batches_requests(monkeypatch):
    monkeypatch.setattr(config, "EMBED_BATCH_SIZE", 2)
    client = FakeClient()
    vectors = embed_texts(client, ["a", "b", "c", "d", "e"], "RETRIEVAL_DOCUMENT")
    assert len(vectors) == 5
    assert [len(call["texts"]) for call in client.models.embed_calls] == [2, 2, 1]
    assert client.models.embed_calls[0]["config"]["task_type"] == "RETRIEVAL_DOCUMENT"


def test_embed_texts_detects_missing_embeddings():
    client = FakeClient()
    original = client.models.embed_content

    def drops_one(model, contents, config=None):
        result = original(model, contents, config)
        result.embeddings = result.embeddings[:1]
        return result

    client.models.embed_content = drops_one
    with pytest.raises(RuntimeError):
        embed_texts(client, ["one", "two"], "RETRIEVAL_DOCUMENT")


def test_generate_returns_stripped_text():
    client = FakeClient(replies=["  hello  "])
    assert generate(client, "hi") == "hello"
