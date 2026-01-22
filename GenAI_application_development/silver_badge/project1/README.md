# Assignment 1: RAG-based PDF Summarization

## Overview
This project implements a Retrieval-Augmented Generation (RAG) system to summarize PDF documents using:
- **Ollama** for local LLM inference
- **LangChain** for RAG orchestration
- **ChromaDB** for vector storage
- **Ollama** for both LLM inference and embeddings

## Prerequisites

1. **Ollama installed** with a model (e.g., llama3.2):
   ```bash
   # Install Ollama from https://ollama.ai
   # Pull a model:
   ollama pull gemma3:270m
   ```

2. **Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

```bash
python project1.py --pdf your_document.pdf
```

### Options:
- `--pdf`: Path to PDF file (required)
- `--model`: Ollama model to use for summarization (default: gemma3:270m)
- `--embedding-model`: Ollama model to use for embeddings (default: nomic-embed-text)
- `--persist`: ChromaDB storage directory (default: ./chroma_db)

### Example:
```bash
python project1.py --pdf sample.pdf --model gemma3:270m
```

## How It Works

1. **PDF Extraction**: Extracts text from PDF using PyPDF2
2. **Text Chunking**: Splits text into chunks (1000 chars with 200 overlap)
3. **Embeddings**: Creates vector embeddings using sentence-transformers
4. **Vector Storage**: Stores in ChromaDB for efficient retrieval
5. **RAG Query**: Retrieves relevant chunks and generates summary with Ollama
6. **Output**: Displays and saves summary to `[filename]_summary.txt`

## Output Files

- `chroma_db/` - Vector database (persisted)
- `[pdf_name]_summary.txt` - Generated summary

## Notes

- First run downloads the sentence-transformer model (~80MB)
- ChromaDB creates a persistent local database
- Adjust chunk size/overlap for different document types
