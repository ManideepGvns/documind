"""DocuMind — RAG Document Q&A Chatbot — Streamlit UI."""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from utils.embeddings import build_index, load_index, search
from utils.pdf_loader import load_pdfs_from_uploads
from utils.retrieval import answer_question, format_sources

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocuMind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state defaults ────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "index" not in st.session_state:
    st.session_state.index = None
if "metadata" not in st.session_state:
    st.session_state.metadata = None
if "docs_loaded" not in st.session_state:
    st.session_state.docs_loaded = False

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 DocuMind")
    st.caption("Ask questions about your documents")

    st.divider()

    # API key input if not set via env
    if not os.getenv("OPENAI_API_KEY"):
        api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
    else:
        st.success("✅ API key loaded from environment")

    st.divider()

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDFs to build the knowledge base",
    )

    if uploaded_files:
        if st.button("📚 Build Knowledge Base", type="primary", use_container_width=True):
            with st.spinner("Parsing PDFs and building index..."):
                try:
                    page_chunks = load_pdfs_from_uploads(uploaded_files)
                    index, metadata = build_index(page_chunks)
                    st.session_state.index = index
                    st.session_state.metadata = metadata
                    st.session_state.docs_loaded = True
                    st.session_state.messages = []  # reset chat for new docs
                    st.success(f"✅ Indexed {len(metadata)} chunks from {len(uploaded_files)} file(s)")
                except Exception as e:
                    st.error(f"Error building index: {e}")

    # Try to load a previously persisted index
    elif not st.session_state.docs_loaded:
        index, metadata = load_index()
        if index is not None:
            st.session_state.index = index
            st.session_state.metadata = metadata
            st.session_state.docs_loaded = True
            st.info("📂 Loaded previous knowledge base from disk")

    if st.session_state.docs_loaded:
        st.divider()
        st.caption(f"📄 {len(st.session_state.metadata)} chunks indexed")
        if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
            for path in ["faiss_index", "faiss_metadata.pkl"]:
                if Path(path).exists():
                    Path(path).unlink()
            st.session_state.index = None
            st.session_state.metadata = None
            st.session_state.docs_loaded = False
            st.session_state.messages = []
            st.rerun()

# ── Main chat area ────────────────────────────────────────────────────────────
st.title("🧠 DocuMind — Document Q&A")

if not st.session_state.docs_loaded:
    st.info("👈 Upload PDFs in the sidebar and click **Build Knowledge Base** to get started.")

    with st.expander("How does this work?"):
        st.markdown("""
**DocuMind uses Retrieval-Augmented Generation (RAG):**

1. **Ingest** — Your PDFs are parsed and split into chunks
2. **Embed** — Each chunk is converted into a semantic vector using OpenAI embeddings
3. **Index** — Vectors are stored in a FAISS index for fast similarity search
4. **Retrieve** — Your question is embedded and matched against the index
5. **Generate** — The most relevant chunks are sent to GPT-4o, which writes a cited answer

Your documents are processed locally. Only the text content is sent to OpenAI's API for embedding and generation.
        """)
else:
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("📄 Sources"):
                    st.markdown(message["sources"])

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        if not os.getenv("OPENAI_API_KEY"):
            st.error("Please enter your OpenAI API key in the sidebar.")
        else:
            # User message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Assistant response
            with st.chat_message("assistant"):
                with st.spinner("Searching documents and generating answer..."):
                    context = search(
                        st.session_state.index,
                        st.session_state.metadata,
                        prompt,
                    )
                    answer = answer_question(prompt, context)
                    sources = format_sources(context)

                st.markdown(answer)
                with st.expander("📄 Sources"):
                    st.markdown(sources)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })
