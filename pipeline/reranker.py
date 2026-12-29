from sentence_transformers import CrossEncoder

import config
from pipeline.chunker import Chunk

_model: CrossEncoder | None = None


def rerank(question: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
    """Re-score chunks with a cross-encoder and return the best `top_k`."""
    global _model
    if _model is None:
        _model = CrossEncoder(config.RERANKER_MODEL)
    scores = _model.predict([(question, c.text) for c in chunks], show_progress_bar=False)
    ranked = sorted(zip(chunks, scores), key=lambda p: p[1], reverse=True)
    return [c for c, _ in ranked[:top_k]]
