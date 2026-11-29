MULTI_QUERY_PROMPT = """Rewrite the user question into {n} different search queries.

Example:
Original: Who founded Google?
Google founders
Google company founders
Larry Page Sergey Brin Google

Now rewrite this original into {n} different search queries. Output only the queries, one per line.
Original: {query}
"""

HISTORY_AWARE_PROMPT = """Rewrite the follow-up question as one standalone question.
Use the chat history to replace words like "it", "they", "he", and "that".
Return only the standalone question.

Chat history:
{history}

Follow-up question: {question}
"""

ANSWER_PROMPT = """Chat history:
{history}

Question: {query}

Documents:
{documents}

Answer the question using only these documents. Use the chat history to understand follow-up questions. If the documents do not contain the answer, say you do not know."""

