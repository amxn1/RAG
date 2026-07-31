"""
Embedding Model
===============
Sentence embedding model for converting text to dense vectors.
Uses pre-trained all-MiniLM-L6-v2 by default (fast and effective).
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Wrapper for sentence transformer embedding model."""

    def __init__(self, config=None):
        if config is None:
            from config import get_config
            config = get_config()

        self.config = config.embedding
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load the sentence transformer model."""
        from sentence_transformers import SentenceTransformer

        logger.info(f"[INFO] Loading embedding model: {self.config.model_name}")
        self.model = SentenceTransformer(
            self.config.model_name,
            cache_folder=str(self.config.cache_dir),
            device=self.config.device,
        )
        dim = self.model.get_embedding_dimension()
        logger.info(f"[OK] Embedding model loaded (dim: {dim}, device: {self.config.device})")

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: Optional[int] = None,
        show_progress: bool = True,
        normalize: Optional[bool] = None,
    ) -> np.ndarray:
        """Encode text(s) into embedding vectors.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            normalize: Whether to L2-normalize embeddings
            
        Returns:
            numpy array of shape (n_texts, embedding_dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        bs = batch_size or self.config.batch_size
        norm = normalize if normalize is not None else self.config.normalize_embeddings

        embeddings = self.model.encode(
            texts,
            batch_size=bs,
            show_progress_bar=show_progress and len(texts) > bs,
            normalize_embeddings=norm,
        )

        return np.array(embeddings)

    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.model.get_sentence_embedding_dimension()

    def similarity(self, text1: str, text2: str) -> float:
        """Compute cosine similarity between two texts."""
        emb1 = self.encode(text1, show_progress=False)
        emb2 = self.encode(text2, show_progress=False)
        return float(np.dot(emb1[0], emb2[0]))


# ============================================================================
# CLI Entry Point
# ============================================================================
if __name__ == "__main__":
    model = EmbeddingModel()

    # Test encoding
    test_texts = [
        "Binary search trees provide O(log n) lookup time.",
        "The time complexity of quicksort is O(n log n) on average.",
        "Photosynthesis converts light energy to chemical energy.",
        "A linked list allows efficient insertion and deletion.",
    ]

    logger.info(f"\nTest encoding {len(test_texts)} texts:")
    embeddings = model.encode(test_texts, show_progress=False)
    logger.info(f"  Shape: {embeddings.shape}")

    # Test similarity
    logger.info(f"\nSimilarity matrix:")
    for i, t1 in enumerate(test_texts):
        row_str = ""
        for j, t2 in enumerate(test_texts):
            sim = float(np.dot(embeddings[i], embeddings[j]))
            if j >= i:
                row_str += f"  [{i}]-[{j}]: {sim:.3f}  "
        logger.info(row_str)

    logger.info(f"\nTexts:")
    for i, t in enumerate(test_texts):
        logger.info(f"  [{i}] {t}")
