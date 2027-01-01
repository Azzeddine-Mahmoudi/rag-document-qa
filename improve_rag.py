import os
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter



embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("OPENAI_API_KEY")
)

# Use the same folder name your indexing script created
vectorstore = Chroma(
    persist_directory="./chroma_db_access",
    embedding_function=embeddings
)

# queries

queries = [
          "What is the secret password?",
          "Does your manager have a car?",
          "What is your favorite river?"
    ]

for query in queries:
    results = vectorstore.similarity_search_with_score(query, k=3)

    # Format result
    retrieved_chunks = []
    for doc, distance in results:
           retrieved_chunks.append({
               'content': doc.page_content,
               'distance': distance,
               'metadata': doc.metadata,
           })

    print(f"\nQuery : {query}")
    
    top = retrieved_chunks[0]    
    similarity = 1 - top['distance'] / 2
    print(f"\nFirst relevant chunk: {top['content'][:80]}...\n")
    print(f"Distance: {top['distance']:.4f}  |  Approx. similarity: {similarity:.2f}")
    print(f"Source: {top['metadata'].get('source', 'unknown')}")

count_before = len(vectorstore.get()["ids"])

# Load and chunk the new document with the same settings as before
loader = TextLoader("new_policy.txt", encoding="utf-8")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)

# Add the new chunks to the existing vector store
vectorstore.add_documents(chunks)

count_after = len(vectorstore.get()["ids"])
print(f"\n\nChunks before: {count_before}")
print(f"Chunks added:  {len(chunks)}")
print(f"Chunks after:  {count_after}")

# The same source file(s) you indexed in the indexing pipeline
SOURCE_FILES = ["test_doc.txt", "new_policy.txt"]

documents = []
for path in SOURCE_FILES:
    documents.extend(TextLoader(path, encoding="utf-8").load())

# Build a second vector store with much smaller chunks

small_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
small_chunks = small_splitter.split_documents(documents)

small_store = Chroma.from_documents(
    small_chunks, embeddings, persist_directory="./chroma_db_small"
)

print(f"\n\nOriginal store (1000 / 200): {len(vectorstore.get()['ids'])} chunks")
print(f"Small store (300 / 50):      {len(small_store.get()['ids'])} chunks")

test_queries = [
    "What is the secret password?",
    "What are the main topics covered?",
    "How many days a week can employees work remotely?",
]

for query in test_queries:
    print(f"\nQuestion: {query}")
    for label, store in [("1000 / 200", vectorstore), ("300 / 50", small_store)]:
        doc, distance = store.similarity_search_with_score(query, k=1)[0]
        print(f"  {label}: distance {distance:.3f} | {doc.page_content[:100]}...")
    

