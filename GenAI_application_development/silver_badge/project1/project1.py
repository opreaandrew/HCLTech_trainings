"""
Assignment 1: 
Use any other open source model in place of openai and do the summarization of a pdf document using langchain and the concept of RAG. use chromadb vector database for this
"""

import os, argparse, PyPDF2
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

def extract_text_from_pdf(pdf_path: str) -> str:
    print(f"Extracting text from: {pdf_path}")
    text = ""
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        for page_num, page in enumerate(pdf_reader.pages):
            text += page.extract_text()
    print(f"Extracted {len(text)} characters from {len(pdf_reader.pages)} pages")
    return text

def create_vector_store(text: str, embedding_model: str, persist_directory: str = "./chroma_db") -> Chroma:
    print("\n Creating vector embeddings...")
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    print(f"Split text into {len(chunks)} chunks")
    
    # Create embeddings
    print(f"Initializing Ollama embeddings with model: {embedding_model}")
    embeddings = OllamaEmbeddings(
        model=embedding_model
    )
    
    # Create vector store
    print("Creating ChromaDB vector store...")
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    print(f"Vector store created at: {persist_directory}")
    
    return vectorstore

def summarize_with_rag(vectorstore: Chroma, llm_model: str = "") -> str:
    print(f"\nInitializing Ollama with model: {llm_model}")
    
    # Initialize Ollama
    llm = Ollama(model=llm_model, temperature=0.3)
    
    # Create prompt template
    template = """You are a helpful assistant that summarizes documents.
    
    Use the following pieces of context to create a comprehensive summary.
    
    Context: {context}
    
    Question: {question}
    
    Provide a clear, concise summary covering the main points:"""
    
    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )
    
    # Create RAG chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
        chain_type_kwargs={"prompt": prompt}
    )
    
    print("RAG chain created")
    
    # Generate summary
    print("\nGenerating summary...")
    query = "Provide a comprehensive summary of this document highlighting the key points, main topics, and important details."
    result = qa_chain.invoke({"query": query})
    
    return result['result']

def main() -> None:
    parser = argparse.ArgumentParser(description='RAG-based PDF Summarization')
    parser.add_argument('--pdf', required=True, help='Path to PDF file')
    parser.add_argument('--model', default='gemma3:270m', help='Ollama model to use for summarization (default: gemma3:270m)')
    parser.add_argument('--embedding-model', default='nomic-embed-text', help='Ollama model to use for embeddings (default: nomic-embed-text)')
    parser.add_argument('--persist', default='./chroma_db', help='ChromaDB persist directory')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.pdf):
        print(f"Error: PDF file not found: {args.pdf}")
        return
    
    print("="*60)
    print("RAG-BASED PDF SUMMARIZATION")
    print("="*60)
    
    # Extract text from PDF
    text = extract_text_from_pdf(args.pdf)
    
    # Create vector store
    vectorstore = create_vector_store(text, args.embedding_model, args.persist)
    
    # Generate summary using RAG
    summary = summarize_with_rag(vectorstore, args.model)
    
    # Display results
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(summary)
    print("\n" + "="*60)
    
    # Save summary to file
    output_file = args.pdf.replace('.pdf', '_summary.txt')
    with open(output_file, 'w') as f:
        f.write(summary)
    print(f"\nSummary saved to: {output_file}")

if __name__ == "__main__":
    main()
