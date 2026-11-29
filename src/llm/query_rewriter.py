from llm.llm_client import LLMClient
from prompts.prompt_templates import MULTI_QUERY_PROMPT


class QueryRewriter:
    """Generate search-query variations with LLMClient."""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    def rewrite(self, query: str, n: int = 3) -> list[str]:
        prompt = MULTI_QUERY_PROMPT.format(query=query, n=n)
        raw = self.llm.generate(prompt, max_new_tokens=128)
        variations = self._parse_variations(raw, query=query, n=n)

        if len(variations) < n:
            for fallback in self._fallback_variations(query, n=n):
                if fallback.lower() in {v.lower() for v in variations}:
                    continue
                variations.append(fallback)
                if len(variations) == n:
                    break

        if not variations:
            raise ValueError("Query rewriter returned no variations.")
        return variations[:n]

    @staticmethod
    def _parse_variations(raw: str, query: str, n: int) -> list[str]:
        variations = []
        seen = {query.strip().lower()}
        for line in raw.splitlines():
            text = line.strip().lstrip("0123456789.-) ").strip()
            if not text:
                continue
            lowered = text.lower()
            if lowered.startswith("original:") or lowered in seen:
                continue
            seen.add(lowered)
            variations.append(text)
            if len(variations) == n:
                break
        return variations

    @staticmethod
    def _fallback_variations(query: str, n: int) -> list[str]:
        templates = [
            f"{query} details",
            f"{query} overview",
            f"facts about {query}",
            f"{query} explanation",
        ]
        return templates[:n]
