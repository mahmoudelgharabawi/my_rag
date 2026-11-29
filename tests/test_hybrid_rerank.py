"""Rerank the chunks returned by the hybrid retriever.

Run from the project root after main.py has built the vector store.
Requires COHERE_API_KEY.

    uv run python tests/test_hybrid_rerank.py
    uv run python tests/test_hybrid_rerank.py "How does Tesla make money?"
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import Reranker
from vectordb.vector_store import VectorStore


def preview(text, limit=140):
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "..."


def check_rerank_uses_hybrid(query, hybrid_docs, reranked, top_n):
    if not hybrid_docs:
        raise AssertionError("Hybrid retriever returned no chunks to rerank.")
    if not reranked:
        raise AssertionError("Reranker returned no chunks.")
    if len(reranked) > top_n:
        raise AssertionError(
            f"Reranker returned {len(reranked)} chunks, expected at most {top_n}."
        )

    hybrid_texts = {doc.page_content for doc in hybrid_docs}
    outside = [doc for doc in reranked if doc.page_content not in hybrid_texts]
    if outside:
        raise AssertionError("Reranker returned a chunk that was not in the hybrid results.")

    missing_scores = [doc for doc in reranked if "relevance_score" not in doc.metadata]
    if missing_scores:
        raise AssertionError("Reranked chunks are missing relevance_score.")


def show(query, hybrid_docs, reranked):
    print("STEP 1: Hybrid Search Results")
    print("-" * 50)
    for i, doc in enumerate(hybrid_docs, start=1):
        print(f"{i:2d}. {preview(doc.page_content)}")
    print(f"\n(Retrieved {len(hybrid_docs)} total chunks for reranking)\n")

    print("STEP 2: After Cohere Reranking")
    print("-" * 50)
    for i, doc in enumerate(reranked, start=1):
        score = doc.metadata.get("relevance_score")
        print(f"{i:2d}. [{score:.4f}] {preview(doc.page_content)}")

    print("\n" + "=" * 80)
    print("Reranker ran on the hybrid retriever results.")
    print(f"Query: {query}")
    print(f"Hybrid chunks: {len(hybrid_docs)}")
    print(f"Reranked chunks: {len(reranked)}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    db_path = ROOT / "db" / "chroma_db"
    if not db_path.exists():
        raise SystemExit(
            "No vector store at db/chroma_db. Run src/my_rag/main.py first."
        )

    query = " ".join(sys.argv[1:]).strip() or "How does Tesla make money?"
    top_n = 10
    store = VectorStore(persist_directory=str(db_path))
    hybrid = HybridRetriever(store, k=15)
    reranker = Reranker(top_n=top_n)

    hybrid_docs = hybrid.run(query)
    reranked = reranker.run(query, hybrid_docs)
    check_rerank_uses_hybrid(query, hybrid_docs, reranked, top_n)
    show(query, hybrid_docs, reranked)


if __name__ == "__main__":
    main()
