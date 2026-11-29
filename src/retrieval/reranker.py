from dotenv import load_dotenv
from langchain_cohere import CohereRerank
from langchain_core.documents import Document

load_dotenv()


class Reranker:
    """Reorder retrieved chunks with Cohere Rerank and keep the top matches."""

    def __init__(self, model: str = "rerank-v3.5", top_n: int = 5):
        self.top_n = top_n
        self.reranker = CohereRerank(model=model, top_n=top_n)

    def run(self, query: str, documents: list[Document]) -> list[Document]:
        if not documents:
            return []
        return list(self.reranker.compress_documents(documents, query))
