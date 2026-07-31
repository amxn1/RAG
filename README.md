# 📚 RAG Study Assistant for College Studies

A streamlined Retrieval-Augmented Generation (RAG) system that processes your college study materials (PDFs) and provides accurate, cited answers using an external Ollama language model.

## 🌟 Features

- **PDF Processing**: Automatic extraction and cleaning of text from college PDFs
- **Google Drive Integration**: Download study materials directly from Google Drive
- **Semantic Search**: ChromaDB vector store with sentence-transformer embeddings
- **RAG Pipeline**: Retrieval-augmented generation for accurate, cited answers
- **Rich CLI**: Beautiful command-line interface with Rich library
- **Gradio Web UI**: Chat-style web interface with source display
- **Ollama Integration**: Uses external Ollama server for language generation (no local training required)

## 🚀 Quick Start

### 1. Setup Environment

```bash
cd c:\RAG
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Install and Run Ollama

You need to have Ollama installed and running locally. Follow the instructions at https://ollama.com/ to install Ollama, then pull a model (e.g., Llama 3):

```bash
ollama pull llama3
```

Make sure the Ollama service is running (it usually starts automatically after installation).

### 3. Process Your Study Materials

Place your PDFs in the `data/raw_pdfs/` directory, or set the `GDRIVE_FOLDER_ID` environment variable to download from Google Drive.

```bash
# Process local PDFs (place them in data/raw_pdfs/ first)
python run_pipeline.py --skip-download

# OR download from Google Drive (replace with your folder ID)
python run_pipeline.py --gdrive-id YOUR_GOOGLE_DRIVE_FOLDER_ID
```

This will:
1. Download PDFs from Google Drive (if configured)
2. Extract and clean text from PDFs
3. Build a vector store index for semantic search

### 4. Use the System

```bash
# Rich CLI
python cli.py

# Gradio Web UI
python app.py
```

## 📂 Project Structure

```
c:\RAG\
├── config.py                 # Central configuration
├── data_processing.py        # PDF extraction & cleaning
├── embedding_model.py        # Sentence embeddings
├── vector_store.py           # ChromaDB vector storage
├── retrieval.py              # Semantic search & retrieval
├── rag_pipeline.py           # RAG service (retrieval + Ollama generation)
├── inference.py              # High-level inference interface
├── cli.py                    # Rich CLI interface
├── app.py                    # Gradio web UI
├── run_pipeline.py           # Pipeline orchestrator
├── requirements.txt          # Dependencies
├── data/
│   ├── raw_pdfs/             # Your college PDFs
│   ├── extracted_text/       # Cleaned text
│   └── training_data/        # Processed training data (unused, kept for compatibility)
├── vector_db/                # ChromaDB storage
└── experimental/             # Removed training scripts (tokenizer, LLM training)
```

## 🔧 Configuration

All settings are in `config.py`. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `data.raw_pdfs_dir` | `data/raw_pdfs` | Directory containing PDF files |
| `data.gdrive_folder_id` | None | Google Drive folder ID (set via env or CLI) |
| `embedding.model_name` | `all-MiniLM-L6-v2` | Sentence transformer model for embeddings |
| `vector_store.chunk_size` | 200 | Words per chunk |
| `vector_store.chunk_overlap` | 40 | Overlap in words between chunks |
| `rag.top_k` | 5 | Number of retrieved passages |
| `rag.temperature` | 0.7 | Generation temperature |
| `rag.prompt_template` | See config.py | Prompt template for RAG generation |
| `interface.gradio_port` | 7860 | Port for Gradio web UI |

Configuration can be overridden via environment variables:
- `GDRIVE_FOLDER_ID`: Google Drive folder ID
- `OLLAMA_HOST`: Ollama server URL (default: `http://localhost:11434`)
- `OLLAMA_MODEL`: Ollama model name (default: `llama3`)

## 💻 Hardware Requirements

- **Minimum**: CPU with 8GB RAM
- **Recommended**: Any modern CPU (embedding model and Ollama handle the heavy lifting)
- **Note**: No GPU required for this version since we use an external Ollama server for generation.

## 📊 Evaluation

```bash
# Test imports and basic functionality
python run_pipeline.py --test-mode
```

## 🔑 Environment Variables

```bash
GDRIVE_FOLDER_ID=your_folder_id    # Google Drive folder ID (optional)
OLLAMA_HOST=http://localhost:11434 # Ollama host (optional, default)
OLLAMA_MODEL=llama3                # Ollama model (optional, default)
```

## License

MIT License — For educational purposes.

## 🔧 Notes on Removed Components

This version has been refactored to focus on retrieval-augmented generation using an external Ollama server. The following components have been moved to the `experimental/` directory:

- Custom BPE tokenizer training (`tokenizer_training.py`)
- Scratch-built transformer language model (`language_model.py`)
- LLM training loop (`train_llm.py`)

These components are retained for experimentation but are not used in the default pipeline. The system now relies entirely on Ollama for language generation, eliminating the need for local model training and reducing hardware requirements.