from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from vectordb.vector_store import VectorStore


class HybridRetriever:
    """Semantic search plus BM25, merged with EnsembleRetriever."""

    def __init__(
        self,
        vector_store: VectorStore,
        k: int = 15,
        weights: tuple[float, float] = (0.7, 0.3),
    ):
        store = vector_store.load()
        documents = self._load_documents(store)
        if not documents:
            raise ValueError("Vector store has no documents for BM25.")

        vector_retriever = store.as_retriever(search_kwargs={"k": k})
        bm25_retriever = BM25Retriever.from_documents(documents)
        bm25_retriever.k = k

        self.retriever = EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=list(weights),
        )

    @staticmethod
    def _load_documents(store) -> list[Document]:
        stored = store.get(include=["documents", "metadatas"])
        texts = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        documents = []
        for text, metadata in zip(texts, metadatas):
            if not text:
                continue
            documents.append(Document(page_content=text, metadata=metadata or {}))
        return documents

    def run(self, query: str) -> list[Document]:
        return self.retriever.invoke(query)
