"""
Inference Interface
===================
High-level interface for end-user querying.
Now uses RAGService directly for simplified architecture.
"""

import time
import logging
import re
from typing import Dict, Optional, List

from rag_pipeline import RAGService
from config import get_config

logger = logging.getLogger(__name__)


class InferenceEngine:
    """High-level inference interface for the RAG system."""

    def __init__(
        self,
        config=None,
        backend_type: str = "local",  # ignored, kept for compatibility
        **backend_kwargs  # ignored, kept for compatibility
    ):
        if config is None:
            config = get_config()
        self.config = config
        self.service = RAGService(config=config)
        self._initialized = False

    def initialize(self):
        """Initialize the inference engine (no-op for this implementation)."""
        self._initialized = True
        logger.info("Inference engine initialized")

    def _ensure_backend_available(self) -> bool:
        """Always returns True as we rely on local services."""
        return self._initialized

    def _select_cited_sources(
        self, answer: str, sources: list
    ) -> tuple[list, bool]:
        """Return the sources explicitly cited by the model, if any.

        The model sees source labels such as [S1]. We only treat those labels as
        citations when they refer to an actual retrieved source; otherwise the
        UI falls back to showing the retrieved evidence without claiming it was
        explicitly cited.
        """
        if not sources:
            return [], False
        # Extract claimed citation IDs from answer (e.g., [S1], [S2])
        cited_ids = set(re.findall(r"\[(S\d+)\]", answer))
        # Map source index to citation ID (S1, S2, ...)
        id_to_source = {
            f"S{i+1}": src for i, src in enumerate(sources)
        }
        # Keep only those that correspond to actual sources
        valid_cited = [id_to_source[cid] for cid in cited_ids if cid in id_to_source]
        return (
            valid_cited,
            len(valid_cited) > 0,
        )

    def ask(
        self,
        question: str,
        top_k: Optional[int] = None,
        temperature: Optional[float] = None,
        show_sources: bool = True,
        use_rag: bool = True,  # Whether to use RAG (retrieval + generation) or direct LLMpickle
    ) -> Dict:
        """Ask a question and get an answer using the RAG service.

        Args:
            question: The user's question
            top_k: Number of passages to retrieve
            temperature: Sampling temperature
            show_sources: Whether to include source info in result
            use_rag: If True, use retrieval-augmented generation. If False, direct LLM query.

        Returns:
            Dict with 'answer', 'sources', 'context_used', 'has_context', 'time_taken', 'question'
        """
        if not self._initialized:
            self.initialize()

        start = time.time()

        if use_rag:
            # RAG path: retrieve context then generate
            result = self.service.query(
                question=question,
                top_k=top_k,
                temperature=temperature,
            )
            answer = result["answer"]
            sources = result["sources"]
            context_used = result["context_used"]
            has_context = result["has_context"]
        else:
            # Direct LLM query (no retrieval)
            # For direct generation, we can pass an empty context or just the question.
            # We'll use the question as prompt, but we could also allow a custom prompt.
            # For simplicity, we treat the question as the prompt.
            answer = self.service.direct_generate(
                prompt=question,
                max_new_tokens=None,  # use service defaults
                temperature=temperature,
                top_p=None,
                top_k=None,
                repetition_penalty=None,
            )
            sources = []
            context_used = ""
            has_context = False

        elapsed = time.time() - start

        result = {
            "answer": answer,
            "sources": sources,
            "context_used": context_used,
            "has_context": has_context,
            "time_taken": elapsed,
            "question": question,
        }

        # If we have sources and want to check for citations, filter them
        if use_rag and result.get("sources"):
            selected_sources, citation_verified = self._select_cited_sources(
                result["answer"], result["sources"]
            )
            result["sources"] = selected_sources
            result["citation_verified"] = citation_verified

        if not show_sources:
            result.pop("sources", None)
            result.pop("context_used", None)

        return result

    def batch_ask(self, questions: list, **kwargs) -> list:
        """Answer multiple questions."""
        return [self.ask(q, **kwargs) for q in kwargs]


# ============================================================================
# CLI Entry Point
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="InferenceEngine")
    parser.add_argument("--backend", type=str, default="local", help="Backend to use (ignored)")
    parser.add_argument("--host", type=str, default="http://localhost:11434", help="Ollama host (ignored)")
    parser.add_argument("--model", type=str, default="llama2", help="Ollama model (ignored)")
    parser.add_argument("--question", type=str, help="Question to answer")

    args = parser.parse_args()

    engine = InferenceEngine(
        backend_type=args.backend,
        host=args.host,
        model=args.model
    )

    question = args.question or input("Enter your question: ")

    logger.info(f"\n[QUESTION] Question: {question}")
    logger.info(f"[BACKEND] Using: {args.backend} (ignored)")

    result = engine.ask(question)

    logger.info(f"\n{'='*60}")
    logger.info(f"Answer:")
    logger.info(f"{'='*60}")
    logger.info(result["answer"])

    if result.get("sources"):
        logger.info(f"\n{'='*60}")
        logger.info(f"Sources:")
        logger.info(f"{'='*60}")
        for s in result["sources"]:
            logger.info(f"  - [{s['score']:.3f}] {s['source']}")