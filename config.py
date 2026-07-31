"""
Configuration Management for RAG Study Assistant
==================================================
Central configuration for document processing, embedding, vector storage,
and RAG pipeline.

Hardware-aware defaults.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ============================================================================
# Base Paths
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
RAW_PDFS_DIR = DATA_DIR / "raw_pdfs"
EXTRACTED_TEXT_DIR = DATA_DIR / "extracted_text"
TRAINING_DATA_DIR = DATA_DIR / "training_data"  # still used for processed text
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"
VECTOR_DB_DIR = PROJECT_ROOT / "vector_db"
LOGS_DIR = PROJECT_ROOT / "logs"


def ensure_directories():
    """Create all required directories if they don't exist."""
    dirs = [
        RAW_PDFS_DIR,
        EXTRACTED_TEXT_DIR,
        TRAINING_DATA_DIR,
        EMBEDDINGS_DIR,
        VECTOR_DB_DIR,
        LOGS_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Hardware Detection
# ============================================================================
def detect_device() -> str:
    """Detect the best available device."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"[GPU] detected: {gpu_name} ({gpu_mem:.1f} GB VRAM)")
            return "cuda"
    except ImportError:
        pass
    print("[WARN] No GPU detected or torch not available, using CPU")
    return "cpu"


DEVICE = detect_device()


# ============================================================================
# Data Processing Configuration
# ============================================================================
@dataclass
class DataConfig:
    """Configuration for PDF processing and text extraction."""
    raw_pdfs_dir: Path = RAW_PDFS_DIR
    extracted_text_dir: Path = EXTRACTED_TEXT_DIR
    training_data_dir: Path = TRAINING_DATA_DIR

    # Text cleaning
    min_line_length: int = 10  # Skip lines shorter than this
    remove_page_numbers: bool = True
    remove_headers_footers: bool = True
    normalize_whitespace: bool = True
    fix_encoding: bool = True

    # Google Drive
    gdrive_folder_id: Optional[str] = None  # Set via environment or CLI


# ============================================================================
# Embedding Configuration
# ============================================================================
@dataclass
class EmbeddingConfig:
    """Configuration for the embedding model."""
    model_name: str = "all-MiniLM-L6-v2"  # Fast and efficient
    cache_dir: Path = EMBEDDINGS_DIR
    batch_size: int = 64
    normalize_embeddings: bool = True
    device: str = DEVICE


# ============================================================================
# Vector Store Configuration
# ============================================================================
@dataclass
class VectorStoreConfig:
    """Configuration for ChromaDB vector storage."""
    persist_dir: str = str(VECTOR_DB_DIR)
    collection_name: str = "college_docs"

    # Chunking
    chunk_size: int = 200  # Words per chunk
    chunk_overlap: int = 40  # Overlap in words
    min_chunk_size: int = 50  # Skip chunks smaller than this

    # Retrieval
    default_top_k: int = 5
    min_similarity_score: float = 0.3  # Minimum cosine similarity


# ============================================================================
# RAG Pipeline Configuration
# ============================================================================
@dataclass
class RAGConfig:
    """Configuration for the RAG pipeline."""
    # Retrieval
    top_k: int = 5
    min_similarity: float = 0.3
    rerank: bool = False

    # Generation
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k_sampling: int = 50
    repetition_penalty: float = 1.2
    do_sample: bool = True

    # Prompt template
    prompt_template: str = (
        "You are a helpful study assistant for engineering courses. "
        "Use the following context from course materials to answer the question. "
        "If the context doesn't contain enough information, say so honestly. "
        "Cite the supporting supplied source labels for factual claims, using "
        "their exact format such as [S1] or [S2]. Do not cite a source label "
        "that is not present in the context.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )


# ============================================================================
# Interface Configuration
# ============================================================================
@dataclass
class InterfaceConfig:
    """Configuration for CLI and Web interfaces."""
    # Gradio
    gradio_port: int = 7860
    gradio_share: bool = False  # Set True for public link

    # CLI
    show_sources: bool = True
    show_confidence: bool = True
    max_sources_display: int = 3


# ============================================================================
# Master Configuration
# ============================================================================
@dataclass
class Config:
    """Master configuration combining all sub-configurations."""
    data: DataConfig = field(default_factory=DataConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    interface: InterfaceConfig = field(default_factory=InterfaceConfig)


def get_config() -> Config:
    """Get the master configuration, creating directories as needed."""
    ensure_directories()
    config = Config()

    # Override Google Drive folder ID from environment if set
    gdrive_id = os.environ.get("GDRIVE_FOLDER_ID")
    if gdrive_id:
        config.data.gdrive_folder_id = gdrive_id

    # Override Ollama host/model from environment if needed (used in backend)
    # These are accessed directly via os.environ in backend.py if needed

    return config


if __name__ == "__main__":
    cfg = get_config()
    print("=" * 60)
    print("RAG Study Assistant Configuration")
    print("=" * 60)
    print(f"  Device:           {DEVICE}")
    print(f"  Project Root:     {PROJECT_ROOT}")
    print(f"  Embedding Model:  {cfg.embedding.model_name}")
    print(f"  Chunk Size:       {cfg.vector_store.chunk_size} words")
    print(f"  Top-K Retrieval:  {cfg.rag.top_k}")
    print("=" * 60)
