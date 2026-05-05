"""RAG chain — combine retrieved context with GPT-4o to answer questions."""

import os

from openai import OpenAI

SYSTEM_PROMPT = """You are a precise document assistant. Answer the user's question using ONLY the provided document excerpts.

Rules:
- Base your answer strictly on the provided context
- If the context doesn't contain enough information, say so clearly
- Always cite your sources using [Source: filename, Page: X] inline
- Be concise but complete
- Do not add information from your training data
"""


def answer_question(question: str, context_chunks: list[dict]) -> str:
    """
    Generate a grounded answer using retrieved document chunks as context.
    Returns the answer string with inline citations.
    """
    if not context_chunks:
        return "I couldn't find relevant content in the uploaded documents to answer this question."

    context_text = "\n\n---\n\n".join(
        f"[Source: {c['source']}, Page: {c['page']}]\n{c['text']}"
        for c in context_chunks
    )

    client = OpenAI()
    response = client.chat.completions.create(
        model=os.getenv("MODEL_NAME", "gpt-4o"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Document excerpts:\n\n{context_text}\n\n---\n\nQuestion: {question}",
            },
        ],
        temperature=0.1,
    )

    return response.choices[0].message.content


def format_sources(context_chunks: list[dict]) -> str:
    """Format retrieved chunks as a readable sources section."""
    seen = set()
    lines = []
    for chunk in context_chunks:
        key = (chunk["source"], chunk["page"])
        if key not in seen:
            seen.add(key)
            lines.append(f"- **{chunk['source']}** — Page {chunk['page']}")
    return "\n".join(lines) if lines else "No sources found."
