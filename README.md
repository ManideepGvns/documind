# DocuMind — RAG Document Q&A Chatbot

> Ask questions about your documents and get answers with source citations — powered by OpenAI and FAISS.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-green) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![License](https://img.shields.io/badge/License-MIT-yellow)

## The Problem

Companies sit on hundreds of PDFs, manuals, and documents. Employees waste hours searching through them manually. DocuMind lets you upload any PDF and instantly ask questions — getting precise, cited answers from the actual document content.

## Demo

<!-- Add your demo GIF or video link here -->
> 📹 Demo video coming soon

**What it looks like:**
- Upload one or more PDFs via the sidebar
- Ask a question in plain English
- Get an answer with the exact source passage highlighted

## Features

- Upload multiple PDFs at once
- Semantic search using FAISS vector store
- Answers grounded in document content (no hallucinations)
- Source citations with page numbers
- Conversation history within a session
- Works fully locally — your documents never leave your machine (except for the OpenAI embedding/completion calls)

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| LLM | OpenAI GPT-4o |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Store | FAISS |
| PDF Parsing | PyMuPDF (fitz) |
| UI | Streamlit |
| Text Splitting | LangChain RecursiveCharacterTextSplitter |

## Project Structure

```
documind/
├── app.py                  # Streamlit UI entrypoint
├── utils/
│   ├── __init__.py
│   ├── pdf_loader.py       # PDF parsing and text extraction
│   ├── embeddings.py       # Embedding generation and FAISS index management
│   └── retrieval.py        # RAG chain — retrieval + generation
├── sample_docs/            # Drop sample PDFs here to test
├── demo/                   # Screenshots and demo assets
├── requirements.txt
├── .env.example
└── README.md
```

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/yourusername/documind.git
cd documind
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your OpenAI API key

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## How It Works

```
PDF Upload → Text Extraction → Chunking → Embedding → FAISS Index
                                                            ↓
User Question → Embed Question → Similarity Search → Top-K Chunks
                                                            ↓
                                          GPT-4o (question + context) → Answer + Sources
```

1. **Ingest:** PDFs are parsed, split into overlapping chunks (~500 tokens), and embedded using OpenAI's embedding model
2. **Index:** Embeddings are stored in a local FAISS index (persisted to disk)
3. **Retrieve:** User questions are embedded and matched against the index using cosine similarity
4. **Generate:** Top-K relevant chunks are sent to GPT-4o as context, which returns a grounded answer

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | required | Your OpenAI API key |
| `CHUNK_SIZE` | 500 | Token size per chunk |
| `CHUNK_OVERLAP` | 50 | Token overlap between chunks |
| `TOP_K_RESULTS` | 4 | Number of chunks retrieved per query |
| `MODEL_NAME` | gpt-4o | OpenAI model to use |

## Use Cases

- **Legal firms** — Search contracts and case documents
- **HR teams** — Query employee handbooks and policies
- **Support teams** — Instant answers from product manuals
- **Researchers** — Ask questions across research papers

## Freelance Context

This was built as a portfolio project demonstrating production-ready RAG architecture. I build custom versions of this for clients — tailored to their document types, with custom UI, authentication, and deployment on AWS/GCP.

**Interested in a custom version for your business?** [Contact me on Upwork](#)

## License

MIT
