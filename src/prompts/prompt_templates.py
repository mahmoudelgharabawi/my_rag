MULTI_QUERY_PROMPT = """Rewrite the user question into {n} different search queries.

Example:
Original: Who founded Google?
Google founders
Google company founders
Larry Page Sergey Brin Google

Now rewrite this original into {n} different search queries. Output only the queries, one per line.
Original: {query}
"""

ANSWER_PROMPT = """Based on the following documents, answer this question: {query}

Documents:
{documents}

Provide a clear, helpful answer using only the information from these documents. If the documents do not contain the answer, say you do not know."""

