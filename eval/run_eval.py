"""
Retrieval eval harness.

Eval set: JSONL, one object per line:
    {"question": "...", "file": "path/to/doc.pdf", "evidence": "verbatim passage that answers it"}

Ground truth is the character span of `evidence` in the parsed document, so it is
independent of how any chunker splits the text. A retrieved chunk is a hit if it is
from the same doc and its [char_start, char_end) overlaps that span.

The corpus is every document in --docs, so documents unrelated to a question act as distractors.
Each eval file is reported separately.

Usage:
    python -m eval.run_eval eval/eval_set.jsonl eval/eval_real.jsonl [--configs fixed,semantic+rerank]
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import config

# Separate store so eval never touches (or locks out) the app's index. Must be set before
# pipeline.store is imported, since it opens the client at import time.
config.QDRANT_PATH = "./qdrant_eval"

from eval.spans import locate_span  # noqa: E402
from pipeline import embedder, parser, retriever, store  # noqa: E402
from pipeline.chunker import FixedChunker, SemanticChunker  # noqa: E402

CHUNKERS = {
    "fixed": FixedChunker,
    "fixed-250": partial(FixedChunker, 250, 25),
    "semantic": SemanticChunker,
}

# config name -> (chunker, rerank?)
CONFIGS = {
    "fixed": ("fixed", False),
    "semantic": ("semantic", False),
    "fixed+rerank": ("fixed", True),
    "semantic+rerank": ("semantic", True),
    "fixed-250": ("fixed-250", False),
    "fixed-250+rerank": ("fixed-250", True),
}

SUPPORTED = {".pdf", ".docx", ".doc", ".txt"}


def load_corpus(docs_dir: str) -> dict[str, parser.ParsedDocument]:
    files = sorted(p for p in Path(docs_dir).iterdir() if p.suffix.lower() in SUPPORTED)
    return {str(p): parser.parse(p) for p in files}


def load_eval_set(path: str, corpus: dict[str, parser.ParsedDocument]) -> list[dict]:
    items = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        doc = corpus.get(row["file"])
        if doc is None:
            sys.exit(f"{path}:{n}: {row['file']} is not in the corpus folder")
        span = locate_span(doc, row["evidence"])
        if span is None:
            sys.exit(f"{path}:{n}: evidence not found verbatim in {row['file']}")
        items.append({"question": row["question"], "doc_id": doc.doc_id, "span": span})
    return items


def _is_hit(chunk, item) -> bool:
    s, e = item["span"]
    return chunk.doc_id == item["doc_id"] and chunk.char_start < e and chunk.char_end > s


def build_index(chunker_name: str, corpus: dict) -> dict:
    collection = f"eval_{chunker_name}"
    store.delete_collection(collection)

    t0 = time.time()
    chunker = CHUNKERS[chunker_name]()
    chunks = [c for doc in corpus.values() for c in chunker.chunk(doc)]
    store.upsert(chunks, embedder.embed([c.text for c in chunks]), collection_name=collection)
    return {
        "collection": collection,
        "chunks": len(chunks),
        "avg_tok": sum(c.token_count for c in chunks) / len(chunks),
        "index_s": time.time() - t0,
    }


def evaluate(index: dict, rerank: bool, items: list[dict], ks: list[int]) -> dict:
    hits = defaultdict(int)
    rr_sum = 0.0
    for item in items:
        results = retriever.retrieve(
            item["question"], top_k=max(ks), collection_name=index["collection"], rerank=rerank
        )
        rank = next((i + 1 for i, c in enumerate(results) if _is_hit(c, item)), None)
        for k in ks:
            hits[k] += rank is not None and rank <= k
        rr_sum += 1 / rank if rank else 0.0

    n = len(items)
    return {**{f"hit@{k}": hits[k] / n for k in ks}, "mrr": rr_sum / n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_sets", nargs="+")
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--ks", default="1,3,5,10")
    args = ap.parse_args()

    ks = [int(k) for k in args.ks.split(",")]
    configs = args.configs.split(",")

    corpus = load_corpus(args.docs)
    sets = {Path(p).stem: load_eval_set(p, corpus) for p in args.eval_sets}
    print(f"corpus: {len(corpus)} document(s); " + ", ".join(f"{k}: {len(v)} questions" for k, v in sets.items()))

    indexes = {}
    for name in configs:
        chunker_name = CONFIGS[name][0]
        if chunker_name not in indexes:
            indexes[chunker_name] = build_index(chunker_name, corpus)
            i = indexes[chunker_name]
            print(f"indexed {chunker_name}: {i['chunks']} chunks, avg {i['avg_tok']:.0f} tokens, {i['index_s']:.0f}s")

    cols = ["config", "chunks"] + [f"hit@{k}" for k in ks] + ["mrr"]
    for set_name, items in sets.items():
        print(f"\n== {set_name} ({len(items)} questions)")
        print(f"{cols[0]:<16}" + "  ".join(f"{c:>8}" for c in cols[1:]))
        for name in configs:
            chunker_name, rerank = CONFIGS[name]
            r = {"chunks": indexes[chunker_name]["chunks"], **evaluate(indexes[chunker_name], rerank, items, ks)}
            print(f"{name:<16}" + "  ".join(f"{r[c]:>8.3f}" if isinstance(r[c], float) else f"{r[c]:>8}" for c in cols[1:]))


if __name__ == "__main__":
    main()
