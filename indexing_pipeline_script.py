# ========================================================================
# MAIN PIPELINE 
# ========================================================================

# Imports
import os
import sys
from langchain_community.document_loaders import TextLoader, PyPDFLoader, UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

def run_rag_pipeline(file_path):

 # STEP 1: Load documents
    print(f"\n[1/4] Loading Document: {file_path}")
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith('.txt'):
        loader = TextLoader(file_path)
    elif file_path.endswith('.md'):
        loader = UnstructuredMarkdownLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")


    docs = loader.load()
    print(f" * Loaded  {len(docs)} document(s)")

 # STEP 2: Chunk documents
    print(f"\n[2/4] Chunking documents")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(docs)

    print(f"Created {len(chunks)} chunks")

    # Tag chunks before indexing (metadata-based access control)
    for chunk in chunks:
      source = chunk.metadata.get("source", "").lower()
      content = chunk.page_content.lower()
      if "security" in source or "password" in content:
        chunk.metadata["access"] = "restricted"
      else:
        chunk.metadata["access"] = "public"

    
    print(f"Created {len(chunks)} chunks")
 
 # STEP 3: Initialize embeddings
    print(f"\n[3/4] Initialising embedding model")
   
    embeddings = OpenAIEmbeddings(
     model="text-embedding-3-small",
     openai_api_key=os.getenv("OPENAI_API_KEY")
    )

    print(f"Embedding model ready")
 
 # STEP 4: Create vector store
    print(f"\n[4/4] Creating vector store")
    vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db_access"
    )
    print(f"Vector store created with {len(chunks)} chunks")

 # STEP 5: Test a query
    print(f"\n[Test] Testing similarity search")
  
    query = "What is the secret password?"
    results = vectorstore.similarity_search(query, k=1)
    print(f" * Query : '{query}'")
    print(f" * Found : {len(results)} relevant chunks")

    for i, result in enumerate(results,1):
       print(f"\n Result {i}:")
       print(f"  {result.page_content[:150]}...")

    print("\n" + "="*70)
    print("* PIPELINE COMPLETE")
    print("="*70)

    return vectorstore


if __name__== "__main__":
   
    # Specify your file path here
    file_path = "test_doc.txt"

    vectorstore = run_rag_pipeline(file_path)

    print("\n* Vector store ready for queries!")
    print("\nTo query:")
    # Run another query
    query = "Tell me about the green character?"
    results = vectorstore.similarity_search(query, k=1)
    print(f"\nQuery: '{query}'")
    print(f" * Found : {len(results)} relevant chunks")
    print(f"Top result: \n{results[0].page_content[:150]}...")
    



