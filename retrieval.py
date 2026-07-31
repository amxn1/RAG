"""
Retrieval System
================
Query encoding and document retrieval with re-ranking support.
"""

import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class Retriever:
    """Document retrieval system using semantic search."""

    def __init__(self, config=None, vector_store=None, embedding_model=None):
        if config is None:
            from config import get_config
            config = get_config()

        self.config = config
        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def _get_vector_store(self):
        """Get or create vector store."""
        if self.vector_store is None:
            from vector_store import VectorStore
            self.vector_store = VectorStore(
                config=self.config,
                embedding_model=self.embedding_model,
            )
        return self.vector_store

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        rerank: Optional[bool] = None,
        source_filter: Optional[str] = None,
    ) -> List[Dict]:
        """Retrieve relevant documents for a query.
        
        Args:
            query: The search query
            top_k: Number of results to return
            min_score: Minimum similarity threshold
            rerank: Whether to apply re-ranking
            source_filter: Filter by source document name
            
        Returns:
            List of results with 'text', 'score', 'metadata'
        """
        store = self._get_vector_store()
        k = top_k or self.config.rag.top_k
        score = min_score or self.config.rag.min_similarity
        do_rerank = rerank if rerank is not None else self.config.rag.rerank

        # Build metadata filter
        where = None
        if source_filter:
            where = {"source": source_filter}

        # Retrieve more results if we'll be re-ranking
        fetch_k = k * 3 if do_rerank else k

        results = store.query(
            query_text=query,
            top_k=fetch_k,
            min_score=score,
            where=where,
        )

        # Re-rank if requested
        if do_rerank and len(results) > k:
            results = self._rerank(query, results, top_k=k)

        # Trim to top_k
        results = results[:k]

        return results

    def _rerank(self, query: str, results: List[Dict], top_k: int) -> List[Dict]:
        """Re-rank results using cross-encoder scoring.
        
        Falls back to keyword-based re-ranking if cross-encoder is not available.
        """
        try:
            from sentence_transformers import CrossEncoder

            # Use a lightweight cross-encoder for re-ranking
            reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

            pairs = [(query, r["text"]) for r in results]
            scores = reranker.predict(pairs)

            for i, score in enumerate(scores):
                results[i]["rerank_score"] = float(score)

            results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        except (ImportError, Exception) as e:
            logger.warning(f"Cross-encoder re-ranking failed: {e}. Using keyword fallback.")
            results = self._keyword_rerank(query, results)

        return results[:top_k]

    def _keyword_rerank(self, query: str, results: List[Dict]) -> List[Dict]:
        """Simple keyword-based re-ranking as fallback."""
        query_words = set(query.lower().split())

        for r in results:
            text_words = set(r["text"].lower().split())
            overlap = len(query_words & text_words)
            r["keyword_score"] = overlap / max(len(query_words), 1)
            # Combine semantic score with keyword score
            r["combined_score"] = r["score"] * 0.7 + r["keyword_score"] * 0.3

        results.sort(key=lambda x: x.get("combined_score", x["score"]), reverse=True)
        return results

    def get_context(
        self,
        query: str,
        top_k: Optional[int] = None,
        max_context_length: int = 2000,
    ) -> tuple:
        """Retrieve and format context for RAG generation.
        
        Args:
            query: The search query
            top_k: Number of passages to retrieve
            max_context_length: Maximum context length in characters
            
        Returns:
            Tuple of (formatted_context: str, sources: List[Dict])
        """
        results = self.retrieve(query, top_k=top_k)

        if not results:
            return "", []

        # Build context string
        context_parts = []
        sources = []
        total_length = 0

        for i, r in enumerate(results):
            passage = r["text"].strip()

            # Check if adding this passage would exceed limit
            if total_length + len(passage) > max_context_length:
                # Truncate if first passage, otherwise skip
                if i == 0:
                    passage = passage[:max_context_length]
                else:
                    break

            source_name = r["metadata"].get("source", "Unknown")
            page_number = r["metadata"].get("page_number")
            citation_id = f"S{len(sources) + 1}"
            location = f"Source: {source_name}"
            if page_number:
                location += f" | Page: {page_number}"
            context_parts.append(
                f"[{citation_id} | {location}]\n{passage}"
            )
            sources.append({
                "citation_id": citation_id,
                "source": source_name,
                "score": r["score"],
                "chunk_index": r["metadata"].get("chunk_index", "?"),
                "page_number": page_number,
                "pdf_relative_path": r["metadata"].get("pdf_relative_path"),
                "preview": passage[:100] + "..." if len(passage) > 100 else passage,
                "content": passage,
            })
            total_length += len(passage)

        formatted_context = "\n\n---\n\n".join(context_parts)
        return formatted_context, sources


# ============================================================================
# CLI Entry Point
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test retrieval system")
    parser.add_argument("query", type=str, nargs="?", help="Query text")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()

    retriever = Retriever()

    query = args.query or input("Enter query: ")
    logger.info(f"\n[SEARCH] Retrieving for: '{query}'")

    context, sources = retriever.get_context(query, top_k=args.top_k)

    logger.info(f"\n{'='*60}")
    logger.info("Retrieved Context:")
    logger.info(f"{'='*60}")
    logger.info(context[:1000])

    logger.info(f"\n{'='*60}")
    logger.info("Sources:")
    logger.info(f"{'='*60}")
    for s in sources:
        logger.info(f"  [{s['score']:.3f}] {s['source']} (chunk {s['chunk_index']})")
