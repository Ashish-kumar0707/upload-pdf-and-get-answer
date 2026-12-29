from sentence_transformers import SentenceTransformer

import config

_model = SentenceTransformer(config.EMBEDDING_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts locally. Returns one vector per text."""
    embeddings = _model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()
