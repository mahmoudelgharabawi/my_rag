"""Ask a question and print reranked chunks plus the grounded answer.

Run from the project root after main.py has built the vector store.
Requires COHERE_API_KEY in the environment.

    uv run python tests/ask_rag.py
    uv run python tests/ask_rag.py "How does Tesla make money?"
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from my_rag.rag import RAGPipeline
from vectordb.vector_store import VectorStore


def show_result(question, documents, answer):
    print("\n" + "=" * 80)
    print("FINAL: RAG with Reranked Context")
    print("-" * 40)
    print(f"Question: {question}")

    if not documents:
        print("No reranked chunks.")
    else:
        print(f"Reranked chunks: {len(documents)}")
        for i, doc in enumerate(documents, start=1):
            score = doc.metadata.get("relevance_score")
            print(f"\n--- Chunk {i} ---")
            print(f"Source: {doc.metadata.get('source', '?')}")
            if score is not None:
                print(f"Relevance: {score:.4f}")
            print(doc.page_content[:300])
            print("-" * 50)

    print("\nGenerated Response:")
    print(answer)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    db_path = ROOT / "db" / "chroma_db"
    if not db_path.exists():
        raise SystemExit(
            "No vector store at db/chroma_db. Run src/my_rag/main.py first."
        )

    pipeline = RAGPipeline(VectorStore(persist_directory=str(db_path)))
    questions = sys.argv[1:]
    if questions:
        for question in questions:
            documents, answer = pipeline.run(question)
            show_result(question, documents, answer)
        return

    print("Ask a question. Press Enter on an empty line to exit.")
    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            break
        documents, answer = pipeline.run(question)
        show_result(question, documents, answer)


if __name__ == "__main__":
    main()
