"""
Test script to benchmark and compare Local LLM vs Ollama LLM in terminal cleanly.
"""
import os
import time
import torch
from pathlib import Path
from inference import InferenceEngine

question = "What are liquid crystals and their properties?"

print("=" * 75)
print(f"TEST QUESTION: {question}")
print("=" * 75)

# ---------------------------------------------------------
# 1. TEST LOCAL FINE-TUNED MODEL (RAG)
# ---------------------------------------------------------
print("\n[1/2] Testing Local Fine-Tuned Model (DistilGPT-2 + LoRA)...")
try:
    local_engine = InferenceEngine(backend_type="local")
    local_engine.pipeline.config.rag.min_similarity = 0.1

    if not local_engine.pipeline._model_loaded:
        local_engine.pipeline.load_model(str(Path("models/finetune/best")))

    start_time = time.time()
    local_result = local_engine.ask(question, top_k=3)
    local_elapsed = time.time() - start_time

    print(f"Status: SUCCESS ({local_elapsed:.2f} seconds)")
    print("-" * 50)
    print("LOCAL MODEL ANSWER:")
    print(local_result["answer"][:400] + "...")
    print("\nRETRIEVED SOURCES:")
    for src in local_result.get("sources", []):
        print(f"  - {src.get('source')}: (Score: {src.get('score'):.3f})")
except Exception as e:
    print(f"Local Model Error: {e}")
    local_elapsed = 0.0

# Clean up GPU memory before testing Ollama
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ---------------------------------------------------------
# 2. TEST OLLAMA MODEL (Llama 3 RAG)
# ---------------------------------------------------------
print("\n" + "=" * 75)
print("[2/2] Testing Ollama Model (Llama 3)...")
print("=" * 75)

try:
    # Use ollama python package directly
    import ollama
    client = ollama.Client(host="http://localhost:11434")

    # Get RAG context from vector store
    from retrieval import Retriever
    from config import get_config
    config = get_config()
    retriever = Retriever(config=config)
    context, sources = retriever.get_context(query=question, top_k=3)

    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer using the context provided:"

    start_time = time.time()
    response = client.generate(model="llama3:latest", prompt=prompt)
    ollama_elapsed = time.time() - start_time

    print(f"Status: SUCCESS ({ollama_elapsed:.2f} seconds)")
    print("-" * 50)
    print("OLLAMA (Llama 3) ANSWER:")
    print(response.get("response", "")[:400] + "...")
    print("\nRETRIEVED SOURCES:")
    for src in sources:
        print(f"  - {src.get('source')}: (Score: {src.get('score'):.3f})")
except Exception as e:
    print(f"Ollama Model Error: {e}")
    ollama_elapsed = 0.0

print("\n" + "=" * 75)
print("FINAL SUMMARY")
print("=" * 75)
print(f"Local Model Time : {local_elapsed:.2f} seconds")
print(f"Ollama Model Time: {ollama_elapsed:.2f} seconds")
print("=" * 75)
