from rag.chunking import Sentence, chunk_pages, chunk_sentences, split_sentences
from rag.loaders import Page


def sentences(*texts):
    return [Sentence(t, "doc.txt", None) for t in texts]


def test_split_sentences_basic():
    assert split_sentences("It was quiet. Night had fully arrived!") == [
        "It was quiet.", "Night had fully arrived!"]


def test_split_sentences_keeps_abbreviations_and_initials():
    text = "Dr. Smith met J. K. Rowling at 5 p.m. on Monday. They talked, e.g. about books."
    assert split_sentences(text) == [
        "Dr. Smith met J. K. Rowling at 5 p.m. on Monday.",
        "They talked, e.g. about books.",
    ]


def test_split_sentences_paragraph_break_ends_sentence():
    assert split_sentences("A heading\n\nFirst line.") == ["A heading", "First line."]


def test_split_sentences_joins_wrapped_lines():
    assert split_sentences("This sentence is\nwrapped over lines.") == [
        "This sentence is wrapped over lines."]


def test_no_words_lost_without_overlap():
    texts = ["one two three", "four five", "six seven eight nine", "ten"]
    groups = chunk_sentences(sentences(*texts), target_words=5, overlap=0)
    flat = [s.text for group in groups for s in group]
    assert flat == texts


def test_check_before_adding_keeps_chunks_under_target():
    groups = chunk_sentences(sentences("a b c", "d e f", "g"), target_words=5, overlap=0)
    assert [[s.text for s in g] for g in groups] == [["a b c"], ["d e f", "g"]]


def test_oversized_sentence_becomes_its_own_chunk():
    long = " ".join(["word"] * 20)
    groups = chunk_sentences(sentences("short one.", long, "also short."), target_words=5, overlap=0)
    assert [[s.text for s in g] for g in groups] == [["short one."], [long], ["also short."]]


def test_overlap_repeats_last_sentence():
    groups = chunk_sentences(sentences("a b", "c d", "e f", "g h"), target_words=4, overlap=1)
    assert [[s.text for s in g] for g in groups] == [["a b", "c d"], ["c d", "e f"], ["e f", "g h"]]


def test_empty_input_gives_no_chunks():
    assert chunk_sentences([], target_words=10) == []


def test_chunk_pages_tracks_sources_and_pages():
    pages = [
        Page("report.pdf", 1, "First page sentence."),
        Page("report.pdf", 2, "Second page sentence."),
        Page("notes.txt", None, "A note."),
    ]
    chunks = chunk_pages(pages, target_words=100, overlap=0)
    assert [c.label for c in chunks] == ["report.pdf, p. 1-2", "notes.txt"]
    assert [c.id for c in chunks] == [0, 1]
