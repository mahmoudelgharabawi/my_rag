from langchain_core.documents import Document

from llm.llm_client import LLMClient
from llm.query_rewriter import QueryRewriter
from prompts.prompt_templates import ANSWER_PROMPT
from retrieval.multi_query_retriever import MultiQueryRetriever
from retrieval.reranker import Reranker
from vectordb.vector_store import VectorStore


class RAGPipeline:
    """Multi-query retrieval, Cohere rerank, then a grounded answer from LLMClient."""

    def __init__(
        self,
        vector_store: VectorStore,
        *,
        llm: LLMClient | None = None,
        top_n: int = 5,
        candidate_k: int = 15,
    ):
        self.llm = llm or LLMClient()
        self.retriever = MultiQueryRetriever(
            vector_store,
            query_rewriter=QueryRewriter(self.llm),
            k=8,
            top_n=candidate_k,
        )
        self.reranker = Reranker(top_n=top_n)

    def retrieve(self, query: str) -> list[Document]:
        candidates = self.retriever.run(query)
        return self.reranker.run(query, candidates)

    def answer(self, query: str, documents: list[Document]) -> str:
        context = "\n".join(f"- {doc.page_content}" for doc in documents)
        prompt = ANSWER_PROMPT.format(query=query, documents=context)
        return self.llm.generate(prompt, max_new_tokens=256)

    def run(self, query: str) -> tuple[list[Document], str]:
        documents = self.retrieve(query)
        return documents, self.answer(query, documents)
