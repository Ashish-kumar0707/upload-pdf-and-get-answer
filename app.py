import hashlib
import tempfile
from pathlib import Path

import streamlit as st

from pipeline import embedder, parser, retriever, store
from pipeline import generator as gen
from pipeline.chunker import FixedChunker

st.set_page_config(page_title="Document Q&A", layout="wide")


# ── Helper ────────────────────────────────────────────────────────────────────

def _show_sources(citations) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})"):
        for i, c in enumerate(citations):
            st.markdown(f"**[{c.number}] {c.filename} — Page {c.page}**")
            st.caption(c.snippet)
            if i < len(citations) - 1:
                st.divider()


# ── Session state ─────────────────────────────────────────────────────────────

if "ingested_docs" not in st.session_state:
    st.session_state.ingested_docs = []   # [{filename, doc_id, pages, chunks}]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []    # [{question, answer, citations}]


# ── Sidebar — upload & ingest ─────────────────────────────────────────────────

with st.sidebar:
    st.title("Documents")

    uploaded = st.file_uploader(
        "Upload a document",
        type=["pdf", "docx", "txt"],
    )

    if uploaded:
        already_ingested = any(
            d["filename"] == uploaded.name for d in st.session_state.ingested_docs
        )

        if already_ingested:
            st.info(f"{uploaded.name} is already ingested.")
        elif st.button("Ingest", type="primary"):
            with st.spinner(f"Processing {uploaded.name} …"):
                suffix = Path(uploaded.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = tmp.name

                doc = parser.parse(tmp_path)

                # Override with real filename so citations are readable
                doc.filename = uploaded.name
                doc.doc_id = hashlib.md5(uploaded.name.encode()).hexdigest()[:12]

                chunker = FixedChunker()
                chunks = chunker.chunk(doc)

                embeddings = embedder.embed([c.text for c in chunks])
                store.upsert(chunks, embeddings)

                Path(tmp_path).unlink(missing_ok=True)

            st.session_state.ingested_docs.append({
                "filename": uploaded.name,
                "doc_id": doc.doc_id,
                "pages": len(doc.pages),
                "chunks": len(chunks),
            })
            st.success(f"Done — {len(chunks)} chunks indexed")

    if st.session_state.ingested_docs:
        st.divider()
        st.subheader("Ingested")
        for d in st.session_state.ingested_docs:
            st.markdown(
                f"**{d['filename']}**  \n"
                f"{d['pages']} page(s) · {d['chunks']} chunks"
            )


# ── Main — chat ───────────────────────────────────────────────────────────────

st.title("Document Q&A")

if not st.session_state.ingested_docs:
    st.info("Upload and ingest a document from the sidebar to start asking questions.")
    st.stop()

# Render chat history
for entry in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        st.write(entry["answer"])
        _show_sources(entry["citations"])

# New question
question = st.chat_input("Ask a question about your documents …")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating …"):
            chunks = retriever.retrieve(question)
            result = gen.generate(question, chunks)

        st.write(result.answer)
        _show_sources(result.citations)

    st.session_state.chat_history.append({
        "question": question,
        "answer": result.answer,
        "citations": result.citations,
    })

    st.rerun()
