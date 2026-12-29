import config
from pipeline import embedder, reranker, store
from pipeline.chunker import Chunk


def retrieve(
    question: str,
    top_k: int = config.TOP_K,
    collection_name: str = config.COLLECTION_NAME,
    rerank: bool = False,
) -> list[Chunk]:
    query_vector = embedder.embed([question])[0]
    if not rerank:
        return store.search(query_vector, top_k=top_k, collection_name=collection_name)
    candidates = store.search(
        query_vector, top_k=max(top_k, config.RERANK_CANDIDATES), collection_name=collection_name
    )
    return reranker.rerank(question, candidates, top_k)
