import re
import heapq
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document


def tokenize(text: str) -> list[str]:
    """
    Fast alphanumeric tokenizer for BM25.
    Converts to lowercase and extracts contiguous word tokens.
    """
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """
    Optimized keyword-based BM25 retriever for exact term, acronym, and numerical matching.
    Uses heapq.nlargest for O(N log k) top-k selection instead of full list sorting.
    """

    def __init__(self, documents: list[Document]):
        self.documents = documents
        self.corpus = [tokenize(doc.page_content) for doc in documents]
        self.bm25 = BM25Okapi(self.corpus) if self.corpus else None

    def search(
        self, query: str, k: int = 5, paper_filter: str | None = None
    ) -> list[dict]:
        """
        Retrieves the top-k documents according to BM25 keyword matching score.

        Args:
            query (str): The search query text.
            k (int): Number of top results to return.
            paper_filter (str, optional): Restrict matches to a specific paper_name.

        Returns:
            list[dict]: List of matched chunks with metadata, page number, and BM25 score.
        """
        tokenized_query = tokenize(query)
        if not tokenized_query or not self.documents or self.bm25 is None:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        if paper_filter:
            eligible_indices = [
                i for i, doc in enumerate(self.documents)
                if doc.metadata.get("paper_name") == paper_filter and scores[i] > 0
            ]
        else:
            eligible_indices = [i for i, s in enumerate(scores) if s > 0]

        if not eligible_indices:
            return []

        top_indices = heapq.nlargest(
            min(k, len(eligible_indices)),
            eligible_indices,
            key=lambda i: scores[i],
        )

        results = []
        for idx in top_indices:
            doc = self.documents[idx]
            results.append({
                "chunk_id": doc.metadata.get("chunk_id"),
                "text": doc.page_content,
                "metadata": doc.metadata,
                "page": doc.metadata.get("page"),
                "paper_name": doc.metadata.get("paper_name"),
                "score": round(float(scores[idx]), 4),
            })

        return results
