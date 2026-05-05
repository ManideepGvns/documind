"""PDF parsing and text extraction with page-level metadata."""

import fitz  # PyMuPDF
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DocumentChunk:
    text: str
    source: str
    page: int


def load_pdf(file_path: str | Path) -> list[DocumentChunk]:
    """Extract text from a PDF, returning one DocumentChunk per page."""
    path = Path(file_path)
    doc = fitz.open(str(path))
    chunks = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()
        if text:
            chunks.append(DocumentChunk(
                text=text,
                source=path.name,
                page=page_num + 1,
            ))

    doc.close()
    return chunks


def load_pdfs_from_uploads(uploaded_files) -> list[DocumentChunk]:
    """Load multiple Streamlit UploadedFile objects into DocumentChunks."""
    all_chunks = []
    for uploaded_file in uploaded_files:
        # Write to a temp path so PyMuPDF can open it
        tmp_path = Path(f"/tmp/{uploaded_file.name}")
        tmp_path.write_bytes(uploaded_file.read())
        all_chunks.extend(load_pdf(tmp_path))
    return all_chunks
