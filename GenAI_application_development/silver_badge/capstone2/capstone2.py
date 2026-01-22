"""
capstone project 2:
 
problem statement:
 
Download Ollama or LM Studio or GPT4all and install on your desktop. Take any private document you have (a pdf or text) and convert it to embeddings (using sentence transformers or any other way) and store the embeddings on to the local vector db, consider chromadb.
 
Then, using python program, build a RAG agent that connects to the desktop LLM, vector db and langchain and a prompt from the user. 
Then user queries specific information from the document, and the RAG agent returns the answer
"""

import os, sys
from typing import List, Optional
from tkinter import Tk, filedialog

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

def load_document(file_path: str) -> List:
    if file_path.endswith(".txt"):
        loader = TextLoader(file_path)
    elif file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        raise ValueError("Unsupported file format. Please use .txt or .pdf")
    return loader.load()

def create_vector_db(documents: List, persist_directory: str = "chroma_db") -> Chroma:
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma.from_documents(texts, embeddings, persist_directory=persist_directory)
    db.persist()
    return db

def query_rag_agent(db: Chroma, query: str) -> str:
    llm = Ollama(model="gemma3:270m")
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=db.as_retriever())
    return qa.run(query)

def main() -> None:
    print("--- Local RAG Agent ---")
    
    # 1. Load Document
    root = Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select your private document",
        filetypes=[("PDF files", "*.pdf"), ("Text files", "*.txt"), ("All files", "*.*")]
    )
    root.destroy()
    
    if not file_path:
        print("No file selected.")
        return
    
    if not os.path.exists(file_path):
        print("File not found.")
        return

    try:
        print("Loading document...")
        documents = load_document(file_path)
        
        print("Creating embeddings and storing in Vector DB...")
        db = create_vector_db(documents)
        print("Database created successfully.")
        
        # 2. Query Loop
        while True:
            query = input("\nEnter your query (or 'quit' to exit): ").strip()
            if query.lower() == 'quit':
                break
            
            if not query:
                continue
                
            print("Thinking...") # modern "loading" wait message
            answer = query_rag_agent(db, query)
            print(f"\nAnswer: {answer}")
            
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
