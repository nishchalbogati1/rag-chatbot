from pathlib import Path

import pytest

from rag import ChatSession, VectorIndex, chunk_pages, config, load_file
from tests.fakes import FakeClient

SAMPLE = Path(__file__).parent.parent / "examples" / "evening_in_the_village.txt"


@pytest.fixture
def chunks():
    return chunk_pages(load_file(SAMPLE), target_words=40, overlap=0)


def test_search_ranks_relevant_chunk_first(chunks, tmp_path):
    client = FakeClient()
    index = VectorIndex.build(client, chunks, cache_dir=tmp_path)
    results = index.search(client, "grandmother cooked lentil soup", top_k=3)
    assert "lentil soup" in results[0][0].text
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_cache_avoids_embedding_twice(chunks, tmp_path):
    first = FakeClient()
    VectorIndex.build(first, chunks, cache_dir=tmp_path)
    assert len(first.models.embed_calls) == 1

    second = FakeClient()
    index = VectorIndex.build(second, chunks, cache_dir=tmp_path)
    assert second.models.embed_calls == []          # loaded from disk
    assert [c.text for c in index.chunks] == [c.text for c in chunks]


def test_cache_changes_when_chunks_change(chunks, tmp_path):
    VectorIndex.build(FakeClient(), chunks, cache_dir=tmp_path)
    other = chunk_pages(load_file(SAMPLE), target_words=80, overlap=0)
    client = FakeClient()
    VectorIndex.build(client, other, cache_dir=tmp_path)
    assert len(client.models.embed_calls) == 1


def test_empty_index_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        VectorIndex.build(FakeClient(), [], cache_dir=tmp_path)


def make_session(chunks, tmp_path, replies):
    client = FakeClient(replies=replies)
    index = VectorIndex.build(client, chunks, cache_dir=tmp_path)
    return client, ChatSession(client, index, top_k=2)


def test_first_question_skips_rewrite(chunks, tmp_path):
    client, session = make_session(chunks, tmp_path, ["They gathered in the square [1]."])
    answer = session.ask("What did the people do in the evening?")
    assert answer.standalone_question == "What did the people do in the evening?"
    assert len(client.models.generate_calls) == 1   # only the answer, no rewrite


def test_follow_up_is_rewritten_before_retrieval(chunks, tmp_path):
    client, session = make_session(chunks, tmp_path, [
        "Maya's grandmother cooked dinner [1].",
        "What did Maya's grandmother cook for dinner?",     # the rewrite
        "Lentil soup and flatbread [1].",
    ])
    session.ask("Who cooked dinner near the river?")
    answer = session.ask("What did she cook?")

    assert answer.standalone_question == "What did Maya's grandmother cook for dinner?"
    assert "lentil soup" in answer.results[0][0].text
    rewrite_prompt = client.models.generate_calls[1]["contents"]
    assert "User: Who cooked dinner near the river?" in rewrite_prompt
    assert "Follow-up question: What did she cook?" in rewrite_prompt


def test_history_stores_only_questions_and_answers(chunks, tmp_path):
    _, session = make_session(chunks, tmp_path, ["An answer [1]."])
    session.ask("Where was the dog?")
    assert session.history == [
        {"role": "user", "parts": [{"text": "Where was the dog?"}]},
        {"role": "model", "parts": [{"text": "An answer [1]."}]},
    ]


def test_prompt_contains_numbered_context_and_rules(chunks, tmp_path):
    client, session = make_session(chunks, tmp_path, ["An answer [1]."])
    session.ask("Who repairs the bridge?")
    call = client.models.generate_calls[0]
    user_prompt = call["contents"][-1]["parts"][0]["text"]
    assert user_prompt.startswith("Context:\n[1] (evening_in_the_village.txt)")
    assert "Question: Who repairs the bridge?" in user_prompt
    assert config.FALLBACK_ANSWER in call["config"]["system_instruction"]


def test_history_is_limited(chunks, tmp_path):
    _, session = make_session(chunks, tmp_path, [])
    session.history_turns = 1
    for i in range(3):
        session.history += [{"role": "user", "parts": [{"text": f"q{i}"}]},
                            {"role": "model", "parts": [{"text": f"a{i}"}]}]
    assert session.history_to_text() == "User: q2\nModel: a2"


def test_empty_question_is_rejected(chunks, tmp_path):
    _, session = make_session(chunks, tmp_path, [])
    with pytest.raises(ValueError):
        session.ask("   ")


def test_reset_clears_history(chunks, tmp_path):
    _, session = make_session(chunks, tmp_path, ["An answer."])
    session.ask("Where was the dog?")
    session.reset()
    assert session.history == []
