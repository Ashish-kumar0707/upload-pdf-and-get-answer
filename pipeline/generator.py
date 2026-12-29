import re
from dataclasses import dataclass

from openai import OpenAI

import config
from pipeline.chunker import Chunk

_client = OpenAI(
    api_key=config.OPENAI_API_KEY,
    base_url=config.OPENAI_BASE_URL,  # None falls back to OpenAI default
)


@dataclass
class Citation:
    number: int
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    # Snippet of the source text shown to the user
    snippet: str


@dataclass
class GeneratedAnswer:
    answer: str
    citations: list[Citation]


def generate(question: str, chunks: list[Chunk]) -> GeneratedAnswer:
    # Number each chunk so the model can cite by [N]
    context_blocks = [
        f"[{i + 1}] (File: {c.filename}, Page: {c.page})\n{c.text}"
        for i, c in enumerate(chunks)
    ]
    context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a precise assistant. Answer the question using ONLY the context provided below.
After each factual claim, add the citation number in brackets, e.g. [1] or [2].
If the answer is not found in the context, respond with: "I don't have enough information to answer this."
Do not make up information.

Context:
{context}

Question: {question}

Answer:"""

    response = _client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )

    answer = response.choices[0].message.content.strip()
    citations = _resolve_citations(answer, chunks)

    return GeneratedAnswer(answer=answer, citations=citations)


def _resolve_citations(answer: str, chunks: list[Chunk]) -> list[Citation]:
    # Find all [N] in the answer, map back to the chunk at index N-1
    cited_numbers = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})

    citations = []
    for n in cited_numbers:
        if 1 <= n <= len(chunks):
            c = chunks[n - 1]
            snippet = c.text[:200] + "..." if len(c.text) > 200 else c.text
            citations.append(Citation(
                number=n,
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                filename=c.filename,
                page=c.page,
                snippet=snippet,
            ))

    return citations
