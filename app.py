"""Web interface. Run with:  streamlit run app.py"""

from pathlib import Path

import streamlit as st

from rag import ChatSession, VectorIndex, chunk_pages, config, load_bytes, load_file
from rag.gemini import MissingAPIKeyError, QuotaExhaustedError, make_client

SAMPLE = Path(__file__).parent / "examples" / "evening_in_the_village.txt"

st.set_page_config(page_title="Chat with your documents", page_icon="📄")
st.title("Chat with your documents")
st.caption("Retrieval-augmented generation with Gemini, built without a RAG framework.")

state = st.session_state
state.setdefault("session", None)
state.setdefault("messages", [])     # what is shown on screen
state.setdefault("indexed_files", [])


def build_index(pages, names):
    try:
        client = make_client()
        chunks = chunk_pages(pages, target_words=chunk_words, overlap=overlap)
        with st.spinner(f"Embedding {len(chunks)} chunks..."):
            index = VectorIndex.build(client, chunks)
    except (MissingAPIKeyError, QuotaExhaustedError, ValueError) as error:
        st.sidebar.error(str(error))
        return
    except Exception as error:
        st.sidebar.error(f"Could not build the index: {error}")
        return
    state.session = ChatSession(client, index, top_k=top_k)
    state.messages = []
    state.indexed_files = names
    st.sidebar.success(f"Ready: {len(chunks)} chunks from {len(names)} file(s).")


# Sidebar: documents and settings
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload .pdf, .txt or .md files",
                               type=["pdf", "txt", "md"], accept_multiple_files=True)

    with st.expander("Settings"):
        top_k = st.slider("Chunks retrieved per question", 1, 10, config.TOP_K)
        chunk_words = st.slider("Target words per chunk", 40, 400, config.CHUNK_TARGET_WORDS, step=20)
        overlap = st.slider("Overlap (sentences)", 0, 3, config.CHUNK_OVERLAP_SENTENCES)
        debug = st.checkbox("Show retrieval details", value=False)

    if st.button("Build index", type="primary", disabled=not uploads):
        pages, names = [], []
        for upload in uploads:
            try:
                pages.extend(load_bytes(upload.name, upload.getvalue()))
                names.append(upload.name)
            except ValueError as error:
                st.error(str(error))
        if pages:
            build_index(pages, names)

    if st.button("Try the sample document"):
        build_index(load_file(SAMPLE), [SAMPLE.name])

    if state.session and st.button("Clear conversation"):
        state.session.reset()
        state.messages = []

    if state.indexed_files:
        st.caption("Indexed: " + ", ".join(state.indexed_files))


def show_sources(message):
    if not message.get("sources"):
        return
    with st.expander("Sources"):
        if debug and message.get("rewritten"):
            st.caption(f"Searched for: {message['rewritten']}")
        for number, (label, score, text) in enumerate(message["sources"], start=1):
            score_text = f" · score {score:.3f}" if debug else ""
            st.markdown(f"**[{number}] {label}**{score_text}")
            st.caption(text)


for message in state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        show_sources(message)

if state.session is None:
    st.info("Upload documents and click **Build index**, or try the sample document.")

question = st.chat_input("Ask a question about your documents", disabled=state.session is None)
if question and question.strip():
    state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer = state.session.ask(question)
        except QuotaExhaustedError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Something went wrong: {error}")
        else:
            message = {
                "role": "assistant",
                "content": answer.text,
                "rewritten": answer.standalone_question if answer.standalone_question != question.strip() else None,
                "sources": [(c.label, s, c.text) for c, s in answer.results],
            }
            st.write(answer.text)
            show_sources(message)
            state.messages.append(message)
