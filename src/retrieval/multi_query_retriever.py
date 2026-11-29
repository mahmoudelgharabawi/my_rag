from langchain_core.documents import Document

from llm.query_rewriter import QueryRewriter
from retrieval.retriever import Retriever
from vectordb.vector_store import VectorStore


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    *,
    rrf_k: int = 60,
    top_n: int = 4,
) -> list[Document]:
    """Merge ranked document lists with Reciprocal Rank Fusion."""
    scores: dict[tuple[str, str], float] = {}
    docs: dict[tuple[str, str], Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = (doc.metadata.get("source", ""), doc.page_content)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            docs[key] = doc

    ordered = sorted(scores, key=scores.get, reverse=True)
    return [docs[key] for key in ordered[:top_n]]


class MultiQueryRetriever:
    """Rewrite a query, search each variant, then fuse the ranked lists with RRF."""

    def __init__(
        self,
        vector_store: VectorStore,
        *,
        query_rewriter: QueryRewriter | None = None,
        n_variations: int = 3,
        k: int = 5,
        score_threshold: float = 0.3,
        rrf_k: int = 60,
        top_n: int = 4,
        include_original: bool = True,
        show_progress: bool = False,
    ):
        self.query_rewriter = query_rewriter or QueryRewriter()
        self.n_variations = n_variations
        self.rrf_k = rrf_k
        self.top_n = top_n
        self.include_original = include_original
        self.show_progress = show_progress
        self.retriever = Retriever(
            vector_store,
            score_threshold=score_threshold,
            k=k,
        )

    def generate_queries(self, query: str) -> list[str]:
        variations = self.query_rewriter.rewrite(query, n=self.n_variations)
        if self.include_original and query not in variations:
            return [query, *variations]
        return variations

    def run(self, query: str) -> list[Document]:
        queries = self.generate_queries(query)

        if self.show_progress:
            print(f"Original Query: {query}\n")
            print("Generated Query Variations:")
            variants = queries[1:] if self.include_original else queries
            for i, variation in enumerate(variants, start=1):
                print(f"{i}. {variation}")
            print("\n" + "=" * 60)

        all_results: list[list[Document]] = []
        for i, variant in enumerate(queries, start=1):
            docs = self.retriever.run(variant)
            all_results.append(docs)

            if self.show_progress:
                print(f"\n=== RESULTS FOR QUERY {i}: {variant} ===")
                print(f"Retrieved {len(docs)} documents:\n")
                for j, doc in enumerate(docs, start=1):
                    preview = doc.page_content[:150].replace("\n", " ")
                    print(f"Document {j}:")
                    print(f"{preview}...\n")
                print("-" * 50)

        fused = reciprocal_rank_fusion(
            all_results,
            rrf_k=self.rrf_k,
            top_n=self.top_n,
        )

        if self.show_progress:
            print("\n" + "=" * 60)
            print(f"RRF fused top {len(fused)} chunk(s).")

        return fused
