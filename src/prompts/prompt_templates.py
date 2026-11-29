MULTI_QUERY_PROMPT = """Rewrite the user question into {n} different search queries.

Example:
Original: Who founded Google?
Google founders
Google company founders
Larry Page Sergey Brin Google

Now rewrite this original into {n} different search queries. Output only the queries, one per line.
Original: {query}
"""
