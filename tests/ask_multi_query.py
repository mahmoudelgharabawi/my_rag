"""Ask questions with multi-query retrieval + RRF and print fused chunks.

Run from the project root after main.py has built the vector store:

    uv run python tests/ask_multi_query.py
    uv run python tests/ask_multi_query.py "How does Tesla make money?"
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retrieval.multi_query_retriever import MultiQueryRetriever
from vectordb.vector_store import VectorStore


def show_chunks(question, chunks):
    print(f"\nFused chunks for: {question}")
    if not chunks:
        print("No chunks after multi-query + RRF.")
        return

    print(f"Chunks returned: {len(chunks)}")
    for i, chunk in enumerate(chunks, start=1):
        print(f"\n--- Chunk {i} ---")
        print(f"Source: {chunk.metadata.get('source', '?')}")
        print(chunk.page_content)
        print("-" * 50)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    db_path = ROOT / "db" / "chroma_db"
    if not db_path.exists():
        raise SystemExit(
            "No vector store at db/chroma_db. Run src/my_rag/main.py first."
        )

    retriever = MultiQueryRetriever(
        VectorStore(persist_directory=str(db_path)),
        show_progress=True,
    )
    questions = sys.argv[1:]
    if questions:
        for question in questions:
            show_chunks(question, retriever.run(question))
        return

    print("Ask a question. Press Enter on an empty line to exit.")
    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            break
        show_chunks(question, retriever.run(question))


if __name__ == "__main__":
    main()
