from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

import config
from pipeline.chunker import Chunk

_client = QdrantClient(path=config.QDRANT_PATH)


def _ensure_collection(collection_name: str) -> None:
    existing = {c.name for c in _client.get_collections().collections}
    if collection_name not in existing:
        _client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=config.EMBEDDING_DIM, distance=Distance.COSINE),
        )


def upsert(
    chunks: list[Chunk],
    embeddings: list[list[float]],
    collection_name: str = config.COLLECTION_NAME,
) -> None:
    _ensure_collection(collection_name)

    points = [
        PointStruct(
            id=chunk.chunk_id,
            vector=embedding,
            payload={
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "filename": chunk.filename,
                "page": chunk.page,
                "text": chunk.text,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "token_count": chunk.token_count,
            },
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]

    _client.upsert(collection_name=collection_name, points=points)


def search(
    query_vector: list[float],
    top_k: int = config.TOP_K,
    collection_name: str = config.COLLECTION_NAME,
) -> list[Chunk]:
    _ensure_collection(collection_name)

    response = _client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
    )

    return [
        Chunk(
            chunk_id=r.payload["chunk_id"],
            doc_id=r.payload["doc_id"],
            filename=r.payload["filename"],
            page=r.payload["page"],
            text=r.payload["text"],
            char_start=r.payload["char_start"],
            char_end=r.payload["char_end"],
            token_count=r.payload["token_count"],
        )
        for r in response.points
    ]


def delete_collection(collection_name: str) -> None:
    existing = {c.name for c in _client.get_collections().collections}
    if collection_name in existing:
        _client.delete_collection(collection_name)
