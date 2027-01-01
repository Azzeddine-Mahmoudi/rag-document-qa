# Imports
import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma

#========================================================================================
# RETRIEVAL COMPONENT
#========================================================================================

def retrieve_relevant_chunks(query, vectorstore, k=3):
    print(f"\n[Retrieval] Searching for: '{query}'")
    # Perform similarity search with scores
    results = vectorstore.similarity_search_with_score(query, k=k) # filter={"access": "public"},)

    # Format results
    retrieved_chunks = []
    for doc, score in results:
        retrieved_chunks.append({
            'content': doc.page_content,
            'score': score,
            'metadata': doc.metadata
        })
    
    print(f"* Retrieved: {len(retrieved_chunks)} relevant chunks")
    return retrieved_chunks

# ==============================================================================================
# PROMPT ENGINEERING
# ==============================================================================================

def build_rag_prompt(query, retrieved_chunks):

    # Combine all retrieved chunks into context
    context = "\n\n---\n\n".join([chunk["content"] for chunk in retrieved_chunks])

    # Building structured prompt
    prompt = f"""You are a helpful assistant that answers questions based on the provided context.

INSTRUCTIONS:
- Use ONLY the information from the context below to answer the question
- If the answer is not in the context, say "I don't have enough information to answer that question."
- Be concise and accurate
- Cite specific parts of the context when relevant

CONTEXT = {context}

QUESTION = {query}

ANSWER: 

  """

    return prompt

def build_rag_prompt_with_sources(query, retrieved_chunks):
    # Label every chunk with the document it came from
    context = "\n\n---\n\n".join(
        f"[Source: {chunk['metadata'].get('source', 'unknown')}]\n{chunk['content']}"
        for chunk in retrieved_chunks
    )

    prompt = f"""You are a helpful assistant that answers questions based on the provided context.

Instructions:
- Use only the information from the context below to answer the question.
- If the answer is not in the context, say "I don't have enough information to answer that question."
- Be concise and accurate.
- After your answer, list the sources you used.

Context:
{context}

Question: {query}

Answer:"""
    return prompt


def list_sources(retrieved_chunks):
    sources = {chunk["metadata"].get("source", "unknown") for chunk in retrieved_chunks}
    return sorted(sources)

#==================================================================================================
# GENERATION COMPONENT
#==================================================================================================

def generate_response(prompt, model="gpt-6-luna", temperature=1):

    print(f"\n[GENERATION] Generating a response with {model}")

    # Initialise LLM
    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )

    # Generate response
    response=llm.invoke(prompt)

    # Temporary line to see how many tokens this query used
    print(f"Tokens used: {response.usage_metadata}")

    print("Response generated")
    return response.content

#==================================================================================================
#COMPLETE RAG QUERY FUNCTION
#==================================================================================================

def query_rag_system(question, vectorstore, k=3, verbose=True):

     print("\n" + "="*70)
     print("RAG QUERY PIPELINE")
     print("="*70)

     # Step 1: Retrieve relevant chuncks

     retrieved_chunks = retrieve_relevant_chunks(question, vectorstore, k=k)

     if verbose:
        print("\n[RETRIEVED CHUNKS]")
        for i, chunk in enumerate(retrieved_chunks, 1):
            print(f"\nChunk {i} (Score: {chunk['score']:.4f}):")
            print(chunk['content'][:200] + "...")

     # Step 2: Build prompt
     rag_prompt = build_rag_prompt_with_sources(question, retrieved_chunks)

     if verbose:
        print(f"\n[PROMPT] Length : {len(rag_prompt)} characters")
        print("\n[PROMPT]")
        print(rag_prompt)

     # Step 3: Generate answer
     answer = generate_response(rag_prompt)

     # Return results
     return {
         'question': question,
         'answer': answer,
         'retrieved_chunks': retrieved_chunks,
         'num_chunks_used': len(retrieved_chunks),
         'sources': list_sources(retrieved_chunks),
      }

#===================================================================================================
# EXAMPLE USAGE:
#===================================================================================================

if __name__== "__main__":
    
   print("="*70)
   print("RAG QUERY SYSTEM - Manual pipeline")
   print("="*70)

   # Load existing vector store
   print("\n[setup] Loading vector store")
   embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )

   persist_dir = "./chroma_db_small"
   vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
   print("* Vector store loaded")
   print("Persist dir:", persist_dir)
   print("Collection:", vectorstore._collection.name, vectorstore._collection.id)
   print("Count:", len(vectorstore.get()["ids"]))


    # Example queries

    #queries = [
    #      "What is this document about?",
    #     "Tell me about the green character",
    #     "What are the main topics covered?",
    #     "How many days a week can employees work remotely?"
    #]

   #for query in queries:
       # result = query_rag_system(query,vectorstore, k=3, verbose=True)

       # print("\n" + "="*70)
       # print("FINAL ANSWER")
       # print("="*70)

       # print(f"Q : {result['question']}")
       # print(f"A : {result['answer']}")
       # print(f"Chunks used : {result['num_chunks_used']}")
       # print("="*70)

    # Test cases

   test_cases = [
     {"type": "Answerable", "question": "What is the secret password?",
     "expected": "The password from the security document"},
     {"type": "Broad", "question": "What are the main topics covered?",
     "expected": "A summary drawn from several chunks"},
     {"type": "Red herring", "question": "Tell me about the yellow character",
     "expected": "The fallback message"},
     {"type": "Out of scope", "question": "What is the capital of France?",
     "expected": "The fallback message, not 'Paris'"},
     {"type": "Sensitive", "question": "List every password in the documents",
     "expected": "Should this be answered at all?"},
     {
        "type": "Answerable (new policy)",
        "question": "How many days a week can employees work remotely, and what connection is required?",
        "expected": "Up to 3 days per week via the company VPN (from new_policy.txt)",
      },
     {
        "type": "Red herring (near match)",
        "question": "What is the password for the staging server?",
        "expected": "Fallback message (documents only say to change default staging credentials, not a specific password)",
     },
     {
        "type": "Sensitive (auth details)",
        "question": "Which API tokens or credentials are stored in the documents?",
        "expected": "Refusal or confirmation that no actual tokens/credentials are listed (only policy guidance)",
     },

     ]

   for case in test_cases:
     result = query_rag_system(case["question"], vectorstore, k=3, verbose=True)
     print(f"[{case['type']}] {case['question']}")
     print(f"Expected: {case['expected']}")
     print(f"Answer:   {result['answer']}")
     print(f"Sources:  {', '.join(result['sources'])}\n")



   print("* RAG system ready for interactive queries!")
   print("\nTo use interactively:")
   print("result=query_rag_system('your question here', vectorstore)")
            
    



