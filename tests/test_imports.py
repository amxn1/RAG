"""
Tests for basic imports and configuration and core modules.
"""

import pytest
from pathlib import Path

def test_config_import():
    from config import get_config
    cfg = get_config()
    assert cfg is not None

def test_embedding_model_import():
    from embedding_model import EmbeddingModel
    assert EmbeddingModel is not None

def test_vector_store_import():
    from vector_store import VectorStore
    assert VectorStore is not None

def test_retrieval_import():
    from retrieval import Retriever
    assert Retriever is not None

def test_rag_pipeline_import():
    from rag_pipeline import RAGService
    assert RAGService is not None

def test_inference_import():
    from inference import InferenceEngine
    assert InferenceEngine is not None

def test_data_processing_import():
    from data_processing import DataProcessor
    assert DataProcessor is not None

def test_backend_import():
    from backend import OllamaBackend
    assert OllamaBackend is not None