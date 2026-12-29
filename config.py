import os
from dotenv import load_dotenv

load_dotenv()

# AI Gateway — MLflow gateway routing to claude-sonnet-4-6
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "not-required")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:5001/gateway/mlflow/v1")

CHUNK_SIZE = 500        # tokens per chunk
CHUNK_OVERLAP = 50      # tokens of overlap between consecutive chunks

# Local sentence-transformers model — runs offline, no API needed
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384     # dimension for all-MiniLM-L6-v2

LLM_MODEL = "project-x"
TOP_K = 10

COLLECTION_NAME = "documents"
QDRANT_PATH = "./qdrant_data"

# Semantic chunking: split a page where adjacent-sentence similarity drops below this percentile
SEMANTIC_BREAK_PERCENTILE = 30
SEMANTIC_MIN_TOKENS = 100   # don't split a chunk smaller than this
# (max chunk size reuses CHUNK_SIZE)

# Cross-encoder reranker: retrieve RERANK_CANDIDATES by vector search, keep the best top_k
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 30
