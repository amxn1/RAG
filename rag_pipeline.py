"""
RAG Service
===========
Retrieval-Augmented Generation service that uses an external LLM (e.g., Ollama)
for generation and a local retriever for context.
"""

import logging
from typing import Dict, Optional, List
from pathlib import Path

from backend import OllamaBackend
from retrieval import Retriever

logger = logging.getLogger(__name__)


class RAGService:
    """Retrieval-Augmented Generation service.

    Combines:
    1. Retrieval: Find relevant document passages using local embeddings
    2. Prompt construction: Format query + context
    3. Generation: Generate answer using external LLM (Ollama)
    """

    def __init__(self, config=None, retriever: Optional[Retriever] = None, ollama_host: Optional[str] = None, ollama_model: Optional[str] = None):
        if config is None:
            from config import get_config
            config = get_config()

        self.config = config
        self.rag_config = config.rag
        self.retriever = retriever
        self.ollama_host = ollama_host
        self.ollama_model = ollama_model
        self._ollama_client = None  # Lazy initialization

    def _get_retriever(self) -> Retriever:
        """Get or create retriever."""
        if self.retriever is None:
            self.retriever = Retriever(config=self.config)
        return self.retriever

    def _get_ollama_client(self) -> OllamaBackend:
        """Get or create Ollama client."""
        if self._ollama_client is None:
            host = self.ollama_host or "http://localhost:11434"
            model = self.ollama_model or "llama3"
            self._ollama_client = OllamaBackend(
                config=self.config,
                host=host,
                model=model
            )
        return self._ollama_client

    def get_context(self, question: str, top_k: Optional[int] = None) -> tuple[str, list]:
        """Retrieve relevant context for a question.

        Args:
            question: The user's question
            top_k: Number of passages to retrieve (defaults to config)

        Returns:
            Tuple of (context_string, sources_list)
        """
        retriever = self._get_retriever()
        context, sources = retriever.get_context(
            query=question,
            top_k=top_k or self.rag_config.top_k,
        )
        return context, sources

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Dict:
        """Answer a question using retrieval-augmented generation.

        Args:
            question: The user's question
            top_k: Number of passages to retrieve
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Dict with 'answer', 'sources', 'context_used', 'has_context'
        """
        # Step 1: Retrieve relevant context
        context, sources = self.get_context(question, top_k=top_k)

        if not context:
            return {
                "answer": "I couldn't find relevant information in the study materials to answer this question.",
                "sources": [],
                "context_used": "",
                "has_context": False,
            }

        # Step 2: Build prompt
        prompt = self.rag_config.prompt_template.format(
            context=context,
            question=question,
        )

        # Step 3: Generate answer using Ollama
        try:
            ollama = self._get_ollama_client()
            answer = ollama.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens or self.rag_config.max_new_tokens,
                temperature=temperature or self.rag_config.temperature,
                top_p=self.rag_config.top_p,
                top_k=self.rag_config.top_k_sampling,
                repetition_penalty=self.rag_config.repetition_penalty,
            )
        except Exception as e:
            logger.error(f"Error generating answer with Ollama: {e}")
            return {
                "answer": f"Error generating response: {str(e)}",
                "sources": sources,
                "context_used": context,
                "has_context": True,
            }

        return {
            "answer": answer.strip(),
            "sources": sources,
            "context_used": context,
            "has_context": True,
        }

    def direct_generate(self, prompt: str, **kwargs) -> str:
        """Generate answer directly from a prompt (no retrieval).

        Args:
            prompt: The prompt to send to the LLM
            **kwargs: Generation parameters (max_new_tokens, temperature, etc.)

        Returns:
            Generated text string
        """
        ollama = self._get_ollama_client()
        return ollama.generate(prompt=prompt, **kwargs)


# ============================================================================
# CLI Entry Point (for testing)
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Service")
    parser.add_argument("question", type=str, nargs="?", help="Question to answer")
    parser.add_argument("--model-path", type=str, help="Path to model (ignored)")
    parser.add_argument("--mode", choices=["scratch", "finetune"], default="finetune", help="Ignored")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--ollama-host", type=str, default=None, help="Ollama host URL")
    parser.add_argument("--ollama-model", type=str, default=None, help="Ollama model name")
    args = parser.parse_args()

    service = RAGService(
        ollama_host=args.ollama_host,
        ollama_model=args.ollama_model
    )

    question = args.question or input("Enter your question: ")
    print(f"\nQuestion: {question}")

    result = service.query(question, top_k=args.top_k)

    print("\n" + "="*60)
    print("Answer:")
    print("="*60)
    print(result["answer"])

    if result["sources"]:
        print("\n" + "="*60)
        print("Sources:")
        print("="*60)
        for s in result["sources"]:
            print(f"  [{s['score']:.3f}] {s['source']}")