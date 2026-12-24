"""Chat with your documents in the terminal.

Usage:
    py cli.py examples/evening_in_the_village.txt
    py cli.py report.pdf notes.txt --debug
"""

import argparse
import sys

from rag import ChatSession, VectorIndex, chunk_pages, config, load_file
from rag.gemini import MissingAPIKeyError, QuotaExhaustedError, make_client

HELP = "Type a question. Commands: /reset (forget the conversation), quit"


def build_session(paths, chunk_words, overlap, top_k, client=None):
    pages = []
    for path in paths:
        pages.extend(load_file(path))
    chunks = chunk_pages(pages, target_words=chunk_words, overlap=overlap)

    client = client or make_client()
    print(f"Indexing {len(chunks)} chunks from {len(paths)} file(s)...")
    index = VectorIndex.build(client, chunks)
    return ChatSession(client, index, top_k=top_k)


def chat_loop(session, debug=False, input_fn=input):
    print(HELP)
    while True:
        try:
            question = input_fn("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        if question == "/reset":
            session.reset()
            print("Conversation cleared.")
            continue

        try:
            answer = session.ask(question)
        except QuotaExhaustedError as error:
            print(f"\n{error}")
            continue
        except Exception as error:   # keep the chat alive after an API error
            print(f"\nSomething went wrong: {error}")
            continue

        if debug:
            if answer.standalone_question != question:
                print(f"\n[rewritten] {answer.standalone_question}")
            for number, (chunk, score) in enumerate(answer.results, start=1):
                print(f"[{number}] score {score:.3f} | {chunk.label} | {chunk.text[:80]}...")

        print(f"\nAssistant: {answer.text}")
        print(f"Sources: {format_sources(answer.results)}")


def format_sources(results):
    """Group passage numbers by source, e.g. 'report.pdf, p. 3 [1][2]; notes.txt [3]'."""
    groups = {}
    for number, (chunk, _score) in enumerate(results, start=1):
        groups.setdefault(chunk.label, []).append(f"[{number}]")
    return "; ".join(f"{label} {''.join(numbers)}" for label, numbers in groups.items())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Chat with your documents (RAG + Gemini).")
    parser.add_argument("files", nargs="+", help=".txt, .md or .pdf files")
    parser.add_argument("--top-k", type=int, default=config.TOP_K, help="chunks retrieved per question")
    parser.add_argument("--chunk-words", type=int, default=config.CHUNK_TARGET_WORDS)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP_SENTENCES,
                        help="sentences repeated between neighbouring chunks")
    parser.add_argument("--debug", action="store_true",
                        help="show rewritten questions and retrieval scores")
    args = parser.parse_args(argv)

    try:
        session = build_session(args.files, args.chunk_words, args.overlap, args.top_k)
    except (FileNotFoundError, ValueError, MissingAPIKeyError, QuotaExhaustedError) as error:
        print(error)
        return 1

    chat_loop(session, debug=args.debug)
    return 0


if __name__ == "__main__":
    sys.exit(main())
