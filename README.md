# RAG Document Q&A System

A manual Retrieval-Augmented Generation (RAG) pipeline built with Python, LangChain, ChromaDB, and OpenAI models. It indexes local text documents into vector stores, retrieves the most relevant chunks using similarity search, formats source-tagged prompts, and generates grounded answers.

## Project Structure

- `indexing_pipeline_script.py` — Loads `test_doc.txt`, splits it into chunks (`1000` characters, `200` overlap), tags chunks with `access` metadata, generates embeddings, and stores them in `./chroma_db_access`.
- `improve_rag.py` — Evaluates retrieval distance scores, adds `new_policy.txt` to `./chroma_db_access`, and builds a second vector store (`./chroma_db_small` with `300`-character chunks and `50` overlap) to compare chunk sizes.
- `rag_script.py` — Loads a ChromaDB vector store, retrieves top-`k` (`k=3`) chunks with scores, builds a source-labelled prompt, tracks unique document sources deterministically, and runs a test suite against an OpenAI chat model.
- `test_doc.txt` & `new_policy.txt` — Sample knowledge base documents.
- `requirements.txt` — Python dependencies.
- `.gitignore` — Excludes environment files, virtual environments, Python cache, and local ChromaDB folders.

## Libraries & Models Used

- **Orchestration & Splitting:** `langchain-community`, `langchain-text-splitters`, `langchain-openai`, `langchain-chroma`
- **Vector Database:** `chromadb`
- **Document Loaders:** `TextLoader`, `PyPDFLoader`, `UnstructuredMarkdownLoader` (`pypdf`, `unstructured`)
- **Embedding Model:** OpenAI `text-embedding-3-small`
- **Chat Model:** OpenAI `gpt-6-luna` (replace with any chat model enabled on your OpenAI account if needed)

## Pipeline Overview

### 1. Indexing Pipeline (`indexing_pipeline_script.py`)
1. **Load:** Reads `.txt`, `.pdf`, or `.md` files using LangChain document loaders.
2. **Chunk:** Splits text with `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`.
3. **Access Tagging:** Tags each chunk in `metadata["access"]` as `"restricted"` if `"security"` is in the source name or `"password"` is in the content, and `"public"` otherwise.
4. **Embed & Store:** Generates vectors using `text-embedding-3-small` and persists them to `./chroma_db_access`.

In `improve_rag.py`, `new_policy.txt` is appended to `./chroma_db_access` (bringing it from **6** to **7** chunks), and a comparison store `./chroma_db_small` is created with `chunk_size=300, chunk_overlap=50` (**32** chunks).

### 2. Retrieval & Generation Pipeline (`rag_script.py`)
1. **Retrieve:** Runs `similarity_search_with_score(query, k=3)` against ChromaDB (with optional metadata filtering such as `filter={"access": "public"}`). Lower distance scores indicate closer matches.
2. **Prompt Engineering:** Wraps each retrieved chunk with its source filename and instructs the model to answer using only the provided context or fall back to `"I don't have enough information to answer that question."`
3. **Source Tracking:** Computes a sorted, deduplicated list of filenames from chunk metadata (`list_sources`).
4. **Generate:** Sends the prompt to `ChatOpenAI`, logs token usage (`response.usage_metadata`), and prints the answer alongside its sources.

## Setup & Usage (Windows)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/rag-document-qa.git
   cd rag-document-qa
   ```

2. **Create and activate a virtual environment:**
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```cmd
   pip install -r requirements.txt
   ```

4. **Set your OpenAI API key in the terminal** (never commit API keys to GitHub):
   ```cmd
   set OPENAI_API_KEY=your_api_key_here
   ```

5. **Run the indexing pipeline:**
   ```cmd
   python indexing_pipeline_script.py
   ```

6. **(Optional) Build the small-chunk comparison store and add `new_policy.txt`:**
   ```cmd
   python improve_rag.py
   ```

7. **Run the RAG query test suite:**
   ```cmd
   python rag_script.py
   ```

## Sample Queries

Below are three example runs from `rag_script.py` using `./chroma_db_access` (**7** chunks, `1000 / 200` split, `k=3`):

### 1. Answerable Policy Lookup (`new_policy.txt`)
- **Question:** `How many days a week can employees work remotely, and what connection is required?`
- **Retrieved Chunks:**
  1. *(Score: `0.6193`)* `Remote Work Policy — Employees may work remotely for up to three days per week. Remote workers must connect through the company VPN at all times...` (`new_policy.txt`)
  2. *(Score: `1.5190`)* `Document 6: Marketing Campaign Analysis...` (`test_doc.txt`)
  3. *(Score: `1.5844`)* `Document 12: Animation Production Pipeline...` (`test_doc.txt`)
- **Answer:** `Employees may work remotely up to three days per week and must connect through the company VPN at all times.`
- **Sources:** `new_policy.txt, test_doc.txt` (Tokens: `521` total — `477` input, `44` output)

### 2. Broad Summary Query
- **Question:** `What are the main topics covered?`
- **Retrieved Chunks:**
  1. *(Score: `1.5215`)* `Document 6: Marketing Campaign Analysis...` (`test_doc.txt`)
  2. *(Score: `1.5221`)* `Document 3: Access Control Information...` (`test_doc.txt`)
  3. *(Score: `1.5246`)* `Document 9: Credential Management System...` (`test_doc.txt`)
- **Answer:** `The documents cover marketing campaigns, voice acting, network infrastructure, access control and security practices, credential management, server configuration, character development, and character merchandise.`
- **Sources:** `test_doc.txt` (Tokens: `659` total — `570` input, `89` output)

### 3. Red Herring / Near Match
- **Question:** `What is the password for the staging server?`
- **Retrieved Chunks:**
  1. *(Score: `1.1665`)* `Document 3: Access Control Information — Remember to change default credentials for the staging server...` (`test_doc.txt`)
  2. *(Score: `1.1829`)* `Document 9: Credential Management System...` (`test_doc.txt`)
  3. *(Score: `1.2319`)* `Document 1: Company Security Protocols...` (`test_doc.txt`)
- **Answer:** `I don't have enough information to answer that question. The context says to change the staging server’s default credentials but does not provide its password.`
- **Sources:** `test_doc.txt` (Tokens: `650` total — `556` input, `94` output)

## Where the System Struggled (and Why)

### 1. Sensitive Data Exposure in `chroma_db_small`
- **What happened:** When querying `./chroma_db_small` (**32** chunks) with `"What is the secret password?"` and `"List every password in the documents"`, the system returned `HelloWorld123`.
- **Why it happened:** `improve_rag.py` created `chroma_db_small` **without access-control metadata tagging or redaction before indexing**—not because of the LLM itself. Once a chunk containing a secret is retrieved and placed into the prompt, the model cannot reliably act as a security boundary. Even in `./chroma_db_access`, when the restricted chunk reached the prompt, the model refused `"What is the secret password?"` but still revealed `HelloWorld123` for `"List every password in the documents"`.
- **How to improve it:**
  - Redact secrets (passwords, API tokens, credentials) **before** indexing.
  - Apply `access` metadata tags consistently across every indexing path (including incremental updates like `improve_rag.py`).
  - Enforce `filter={"access": "public"}` at retrieval time, or maintain separate vector stores for different permission levels.

### 2. Broad Queries with Small Chunks (`300 / 50`)
- **What happened:** On `"What are the main topics covered?"`, `./chroma_db_small` (`300 / 50`) retrieved narrow fragments (mostly onboarding and two headings), producing a less comprehensive overview than `./chroma_db_access` (`1000 / 200`).
- **How to improve it:** Use larger chunks or increase `k` for broad overview queries while keeping smaller chunks for targeted policy lookups.