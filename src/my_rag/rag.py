from langchain_core.documents import Document

from llm.llm_client import LLMClient
from prompts.prompt_templates import ANSWER_PROMPT, HISTORY_AWARE_PROMPT
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import Reranker
from vectordb.vector_store import VectorStore


class RAGPipeline:
    """Hybrid search, Cohere rerank, then a grounded answer from LLMClient."""

    def __init__(
        self,
        vector_store: VectorStore,
        *,
        llm: LLMClient | None = None,
        k: int = 15,
        top_n: int = 10,
    ):
        self.llm = llm or LLMClient()
        self.retriever = HybridRetriever(vector_store, k=k)
        self.reranker = Reranker(top_n=top_n)

    def retrieve(self, query: str) -> list[Document]:
        candidates = self.retriever.run(query)
        return self.reranker.run(query, candidates)

    def standalone_question(self, question: str, history: list[dict]) -> str:
        """Turn a follow-up into a standalone search query using chat history."""
        if not history:
            return question

        prompt = HISTORY_AWARE_PROMPT.format(
            history=format_history(history),
            question=question,
        )
        raw = self.llm.generate(prompt, max_new_tokens=64).strip().strip('"')
        standalone = raw.splitlines()[0].strip() if raw else ""
        if not standalone or standalone.lower().startswith("standalone question"):
            return question
        return standalone

    def answer(self, query: str, documents: list[Document], history: list[dict] | None = None) -> str:
        context = "\n".join(f"- {doc.page_content}" for doc in documents)
        prompt = ANSWER_PROMPT.format(
            query=query,
            documents=context,
            history=format_history(history or []) or "None",
        )
        return self.llm.generate(prompt, max_new_tokens=256)

    def chat(self, question: str, history: list[dict]) -> dict:
        standalone = self.standalone_question(question, history)
        documents = self.retrieve(standalone)
        return {
            "answer": self.answer(question, documents, history),
            "documents": documents,
            "standalone_question": standalone,
        }

    def run(self, query: str) -> tuple[list[Document], str]:
        documents = self.retrieve(query)
        return documents, self.answer(query, documents)


def format_history(history: list[dict]) -> str:
    lines = []
    for message in history[-6:]:
        role = "User" if message.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {message.get('content', '')}")
    return "\n".join(lines)
