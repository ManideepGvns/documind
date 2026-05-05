"""Embedding generation and FAISS index management."""

import os
import pickle
from pathlib import Path

import faiss
import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

from utils.pdf_loader import DocumentChunk

INDEX_PATH = Path("faiss_index")
METADATA_PATH = Path("faiss_metadata.pkl")


def _get_splitter() -> RecursiveCharacterTextSplitter:
    chunk_size = int(os.getenv("CHUNK_SIZE", 500))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 50))
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )


def build_index(page_chunks: list[DocumentChunk]) -> tuple[faiss.Index, list[dict]]:
    """
    Split page chunks into smaller pieces, embed them, and build a FAISS index.
    Returns the index and a metadata list (one entry per vector).
    """
    splitter = _get_splitter()
    embedder = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))

    texts = []
    metadata = []

    for chunk in page_chunks:
        sub_chunks = splitter.split_text(chunk.text)
        for sub in sub_chunks:
            texts.append(sub)
            metadata.append({"source": chunk.source, "page": chunk.page, "text": sub})

    vectors = embedder.embed_documents(texts)
    matrix = np.array(vectors, dtype="float32")

    # Normalise for cosine similarity
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    # Persist to disk
    faiss.write_index(index, str(INDEX_PATH))
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)

    return index, metadata


def load_index() -> tuple[faiss.Index, list[dict]] | tuple[None, None]:
    """Load a previously built FAISS index from disk, or return (None, None)."""
    if INDEX_PATH.exists() and METADATA_PATH.exists():
        index = faiss.read_index(str(INDEX_PATH))
        with open(METADATA_PATH, "rb") as f:
            metadata = pickle.load(f)
        return index, metadata
    return None, None


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string and normalise it."""
    embedder = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    vector = embedder.embed_query(query)
    arr = np.array([vector], dtype="float32")
    faiss.normalize_L2(arr)
    return arr


def search(index: faiss.Index, metadata: list[dict], query: str, top_k: int | None = None) -> list[dict]:
    """Return the top-K most relevant chunks for a query."""
    if top_k is None:
        top_k = int(os.getenv("TOP_K_RESULTS", 4))

    query_vec = embed_query(query)
    _, indices = index.search(query_vec, top_k)

    results = []
    for idx in indices[0]:
        if idx != -1:
            results.append(metadata[idx])
    return results
