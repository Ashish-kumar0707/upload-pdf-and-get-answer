from dataclasses import dataclass
from typing import Protocol
import re
import uuid

import numpy as np
import tiktoken

import config
from pipeline import embedder
from pipeline.parser import ParsedDocument, PageContent


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str
    char_start: int   # offset in the full concatenated document string
    char_end: int
    token_count: int


class Chunker(Protocol):
    def chunk(self, doc: ParsedDocument) -> list[Chunk]: ...


class FixedChunker:
    """
    Splits each page into windows of `chunk_size` tokens with `overlap` token overlap.
    Chunk IDs are deterministic: same file + same position always gives the same ID.
    """

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        overlap: int = config.CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._enc = tiktoken.get_encoding("cl100k_base")

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks = []
        for page in doc.pages:
            chunks.extend(self._chunk_page(doc, page))
        return chunks

    def _chunk_page(self, doc: ParsedDocument, page: PageContent) -> list[Chunk]:
        tokens = self._enc.encode(page.text)
        chunks = []
        start = 0

        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self._enc.decode(chunk_tokens)

            # char offsets: decode prefix up to `start` to find where this chunk starts
            prefix_text = self._enc.decode(tokens[:start])
            char_start = page.char_start + len(prefix_text)
            char_end = char_start + len(chunk_text)

            chunk_id = str(uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{doc.doc_id}_{page.page_num}_{start}",
            ))

            chunks.append(Chunk(
                chunk_id=chunk_id,
                doc_id=doc.doc_id,
                filename=doc.filename,
                page=page.page_num,
                text=chunk_text,
                char_start=char_start,
                char_end=char_end,
                token_count=len(chunk_tokens),
            ))

            if end == len(tokens):
                break
            start += self.chunk_size - self.overlap

        return chunks


_SENTENCE_RE = re.compile(r"[^.!?]*(?:[.!?]+|$)\s*", re.DOTALL)


class SemanticChunker:
    """
    Splits each page into sentences, embeds them, and starts a new chunk where similarity between
    adjacent sentences falls below the page's `break_percentile`. Chunks never exceed `max_tokens`
    (a single longer sentence becomes its own chunk) and are not split below `min_tokens`.
    """

    def __init__(
        self,
        max_tokens: int = config.CHUNK_SIZE,
        min_tokens: int = config.SEMANTIC_MIN_TOKENS,
        break_percentile: float = config.SEMANTIC_BREAK_PERCENTILE,
    ):
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.break_percentile = break_percentile
        self._enc = tiktoken.get_encoding("cl100k_base")

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        chunks = []
        for page in doc.pages:
            chunks.extend(self._chunk_page(doc, page))
        return chunks

    def _chunk_page(self, doc: ParsedDocument, page: PageContent) -> list[Chunk]:
        spans = [(m.start(), m.end()) for m in _SENTENCE_RE.finditer(page.text) if m.group().strip()]
        if not spans:
            return []

        sentences = [page.text[s:e] for s, e in spans]
        tokens = [len(self._enc.encode(s)) for s in sentences]

        vecs = np.array(embedder.embed(sentences))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
        sims = (vecs[:-1] * vecs[1:]).sum(axis=1)
        threshold = np.percentile(sims, self.break_percentile) if len(sims) else -1.0

        groups, current, current_tokens = [], [0], tokens[0]
        for i in range(1, len(sentences)):
            too_big = current_tokens + tokens[i] > self.max_tokens
            topic_shift = sims[i - 1] < threshold and current_tokens >= self.min_tokens
            if too_big or topic_shift:
                groups.append(current)
                current, current_tokens = [i], tokens[i]
            else:
                current.append(i)
                current_tokens += tokens[i]
        groups.append(current)

        chunks = []
        for g in groups:
            start, end = spans[g[0]][0], spans[g[-1]][1]
            chunks.append(Chunk(
                chunk_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc.doc_id}_{page.page_num}_s{start}")),
                doc_id=doc.doc_id,
                filename=doc.filename,
                page=page.page_num,
                text=page.text[start:end],
                char_start=page.char_start + start,
                char_end=page.char_start + end,
                token_count=sum(tokens[i] for i in g),
            ))
        return chunks
