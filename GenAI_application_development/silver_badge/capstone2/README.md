# Silver Badge Capstone Project 2

## Overview
This project implements a fully local RAG (Retrieval-Augmented Generation) agent that:
1.  Ingests a private document (Text or PDF) via a GUI file picker.
2.  Creates embeddings using `sentence-transformers`.
3.  Stores embeddings in a local ChromaDB vector database.
4.  Allows the user to query the document using a local LLM (Ollama).

## Project Structure
```
capstone2/
├── capstone2.py           # Main application script
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── chroma_db/            # ChromaDB vector database (created on first run)
```

## Requirements
-   Python 3.8+
-   Ollama installed and running locally
-   A model pulled in Ollama (default is `gemma3:270m`)
-   tkinter (comes with Python on most systems; on Linux you may need: `sudo apt install python3-tk`)

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Install Ollama**:
    Download and install Ollama from [ollama.com](https://ollama.com).
    Pull the model:
    ```bash
    ollama pull gemma3:270m
    ```

3.  **Run the Project**:
    ```bash
    python capstone2.py
    ```

## Usage
1.  A file picker dialog will open automatically when you run the program.
2.  Select your private document (`.txt` or `.pdf` file) using the GUI.
3.  The program will process the document and create embeddings.
4.  Ask questions about the document content in the terminal.
5.  Type `quit` to exit.

## Notes
- **tkinter**: Part of Python's standard library; not included in `requirements.txt`
- **ChromaDB**: The vector database is persisted in the `chroma_db/` directory
- **First run**: Initial document processing may take a few moments
