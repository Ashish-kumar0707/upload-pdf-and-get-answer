import sys

from pipeline import parser, store, embedder, retriever, generator
from pipeline.chunker import FixedChunker


def ingest(filepath: str) -> None:
    print(f"Parsing {filepath} ...")
    doc = parser.parse(filepath)
    print(f"  {len(doc.pages)} page(s) | doc_id: {doc.doc_id}")

    print("Chunking ...")
    chunker = FixedChunker()
    chunks = chunker.chunk(doc)
    print(f"  {len(chunks)} chunks")

    print("Embedding ...")
    embeddings = embedder.embed([c.text for c in chunks])

    print("Storing in vector DB ...")
    store.upsert(chunks, embeddings)
    print(f"Done. {len(chunks)} chunks indexed from {doc.filename}\n")


def query(question: str) -> None:
    print(f"\nQuestion: {question}\n")

    chunks = retriever.retrieve(question)
    print(f"Retrieved {len(chunks)} chunks\n")

    result = generator.generate(question, chunks)

    print("Answer:")
    print(result.answer)

    if result.citations:
        print("\nSources:")
        for c in result.citations:
            print(f"  [{c.number}] {c.filename}  —  page {c.page}")
            print(f"       \"{c.snippet}\"")


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python main.py ingest <filepath>")
        print("  python main.py query \"<question>\"")
        sys.exit(1)

    command = sys.argv[1]

    if command == "ingest":
        ingest(sys.argv[2])
    elif command == "query":
        query(" ".join(sys.argv[2:]))
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
