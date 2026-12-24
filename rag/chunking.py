"""Split documents into sentences, then group sentences into chunks.

Chunks are built from whole sentences, so a sentence is never cut in half.
"""

import re
from dataclasses import dataclass, field

from . import config

# Words ending in a full stop that usually do NOT end a sentence.
ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.",
    "fig.", "no.", "vol.", "approx.", "inc.", "ltd.", "co.", "dept.", "al.",
}

# A possible sentence end: . ! or ? (optionally followed by a closing quote or
# bracket), then whitespace.
_BOUNDARY = re.compile(r"([.!?]+[\"')\]]*)\s+")


@dataclass
class Sentence:
    text: str
    source: str
    page: int | None


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    pages: list = field(default_factory=list)

    @property
    def label(self):
        """A short citation label, for example 'report.pdf, p. 3-4'."""
        if not self.pages:
            return self.source
        first, last = self.pages[0], self.pages[-1]
        pages = f"p. {first}" if first == last else f"p. {first}-{last}"
        return f"{self.source}, {pages}"


def word_count(text):
    return len(text.split())


def _is_abbreviation(word):
    word = word.strip("\"')]").lower()
    if word in ABBREVIATIONS:
        return True
    if re.fullmatch(r"[a-z]\.", word):          # an initial, as in "J. Smith"
        return True
    if re.fullmatch(r"([a-z]\.){2,}", word):    # "e.g.", "i.e.", "u.s."
        return True
    return False


def split_sentences(text):
    """Split text into sentences.

    Blank lines always end a sentence (they separate paragraphs). Inside a
    paragraph, a full stop only ends a sentence when the word before it is
    not an abbreviation and the next character looks like a sentence start.
    """
    sentences = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue

        start = 0
        for match in _BOUNDARY.finditer(paragraph):
            candidate = paragraph[start:match.end(1)]
            words = candidate.split()
            if not words or _is_abbreviation(words[-1]):
                continue
            next_char = paragraph[match.end():match.end() + 1]
            if next_char and not (next_char.isupper() or next_char.isdigit() or next_char in "\"'(["):
                continue
            sentences.append(candidate.strip())
            start = match.end()

        rest = paragraph[start:].strip()
        if rest:
            sentences.append(rest)
    return sentences


def chunk_sentences(sentences, target_words=config.CHUNK_TARGET_WORDS,
                    overlap=config.CHUNK_OVERLAP_SENTENCES):
    """Group sentences into chunks of about `target_words` words.

    Same idea as chunk_by_word() from the learning version: check BEFORE
    adding a sentence whether it would push the chunk over the target. If it
    would, close the chunk and start a new one. A single sentence longer than
    the target becomes a chunk of its own.

    New here: `overlap` repeats the last few sentences of each chunk at the
    start of the next one, so an idea that crosses a chunk boundary is still
    found in one piece.
    """
    chunks = []
    current = []
    count = 0

    for sentence in sentences:
        n = word_count(sentence.text)

        if current and count + n > target_words:
            chunks.append(current)
            current = current[-overlap:] if overlap > 0 else []
            count = sum(word_count(s.text) for s in current)
            # If even the overlap leaves no room, start the new chunk empty.
            if current and count + n > target_words:
                current = []
                count = 0

        current.append(sentence)
        count += n

    if current:
        chunks.append(current)
    return chunks


def chunk_pages(pages, target_words=config.CHUNK_TARGET_WORDS,
                overlap=config.CHUNK_OVERLAP_SENTENCES):
    """Turn loaded pages into Chunk objects. Chunks never mix two documents."""
    by_source = {}
    for page in pages:
        for text in split_sentences(page.text):
            by_source.setdefault(page.source, []).append(Sentence(text, page.source, page.page))

    chunks = []
    for source, sentences in by_source.items():
        for group in chunk_sentences(sentences, target_words, overlap):
            page_numbers = sorted({s.page for s in group if s.page is not None})
            chunks.append(Chunk(
                id=len(chunks),
                text=" ".join(s.text for s in group),
                source=source,
                pages=page_numbers,
            ))
    return chunks
