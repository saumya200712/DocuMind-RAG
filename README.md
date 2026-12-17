# DocuMind-RAG

An AI-powered document assistant built using Retrieval-Augmented Generation (RAG). Upload PDFs, ask questions in natural language, and receive context-aware answers grounded in your documents.

---

# Week 1 – Foundations & Environment Setup

**Goal:** Understand the fundamentals of AI, embeddings, semantic search, vector databases, and prepare the development environment.

## 1. AI and LLM Fundamentals

- Explored real-world applications of AI in platforms such as YouTube, Instagram, and Flipkart.
- Studied Large Language Models (LLMs) and their training data.
- Researched open-source models such as Sarvam AI and Meta LLaMA.

## 2. Understanding Search and Embeddings

- Learned semantic search vs. keyword search.
- Understood embeddings and their importance in RAG.
- Studied word embeddings vs. text embeddings.
- Explored popular embedding models and their characteristics.

## 3. Distance Metrics

Studied commonly used similarity and distance metrics:

- Cosine Similarity
- Euclidean Distance
- Dot Product

## 4. Python and Environment Management

- Revised Python fundamentals, including functions, imports, and classes.
- Installed Miniconda and Poetry.
- Explored dependency and environment management.
- Practiced setting up Python projects with FastAPI, LangChain, and Gradio.

## 5. Docker and Vector Databases

- Studied Docker images, containers, and volume mounting.
- Explored FastAPI application setup.
- Learned Qdrant vector database fundamentals.
- Studied embedding insertion and vector similarity search.

---

# Week 2 – Building the Core RAG Application

**Goal:** Develop the core document ingestion, retrieval, and question-answering pipeline.

## Task 1: LangChain Basics and Semantic Search

- Learned LangChain prompts, chains, and LLM integration.
- Explored embedding generation and vector storage.
- Studied semantic retrieval using Qdrant.
- Worked on integrating Gradio for the chatbot interface.

## Task 2: Document Ingestion Pipeline

Implemented a PDF ingestion pipeline that converts uploaded documents into searchable vector embeddings.

### Features Implemented

- PDF upload interface using Gradio.
- PDF text extraction using LangChain PyPDFLoader.
- Text splitting using RecursiveCharacterTextSplitter.
- Metadata preservation for document chunks.
- Embedding generation using `sentence-transformers/all-MiniLM-L6-v2`.
- Vector storage using a local Qdrant database.

### Chunking Configuration

| Parameter | Value |
|---|---:|
| Chunk Size | 500 characters |
| Chunk Overlap | 50 characters |

### Testing Results

- Successfully uploaded a 9-page PDF.
- Extracted document text.
- Generated 29 text chunks.
- Displayed extracted chunks through Gradio.

### Files Created

- `ingestion/pdf_loader.py`
- `ingestion/text_splitter.py`
- `app/pdf_upload.py`

## Task 3: Retrieval-Augmented Generation (RAG)

Implemented the core retrieval workflow.

### RAG Workflow

1. User submits a question.
2. Qdrant searches for relevant document chunks.
3. The retriever fetches the top 5 results.
4. Retrieved context and the user query are passed to the LLM.
5. Groq generates a context-aware response.

### Key Components

- **Qdrant:** Vector database for storing and retrieving embeddings.
- **LangChain:** Connects the retrieval and LLM components.
- **Retriever:** Finds relevant document chunks.
- **Groq:** Provides LLM inference and answer generation.
- **Gradio:** Provides the chatbot interface.

## Task 4: Naive Chunking vs. Late Chunking

Studied how different chunking strategies affect contextual retrieval.

### Naive Chunking

- Splits documents into smaller chunks before embedding.
- Can separate related information across chunk boundaries.
- May result in incomplete contextual retrieval.

### Late Chunking

Explored contextual token embeddings using Jina AI embeddings.

**Curriculum Configuration:**

| Parameter | Value |
|---|---:|
| Larger Context | 6,000 tokens |
| Smaller Chunks | 1,000 tokens |
| Chunk Overlap | 100 tokens |

### Implementation Files

- `ingestion/naive_chunking.py`
- `ingestion/late_chunking.py`
- `ingestion/late_retriever.py`
- `ingestion/compare_chunking.py`

### Key Learning

Late chunking uses broader document context during embedding generation, helping preserve semantic relationships across smaller chunks.

**Implementation Status:** Naive and late chunking workflows have been developed. Comparative performance evaluation remains to be validated.

---

# Week 3 – Making it Smarter & Production-Ready

**Goal:** Improve retrieval accuracy, introduce safety mechanisms, and prepare the application for deployment.

## Task 1: Re-ranking with Cross-Encoders

Introduced a Cross-Encoder-based re-ranking mechanism to improve the relevance of retrieved document chunks.

### 1. Bi-Encoder vs. Cross-Encoder

**Bi-Encoder:**
- Encodes queries and documents separately.
- Enables fast similarity-based retrieval.
- Used during initial Qdrant retrieval.

**Cross-Encoder:**
- Processes the query and document together.
- Calculates a relevance score for each query-document pair.
- Helps identify the most relevant retrieved chunks.

### 2. Re-ranking Workflow

1. User submits a query.
2. Qdrant retrieves the top-k candidate chunks.
3. The query and retrieved chunks are passed through a Cross-Encoder.
4. The model generates relevance scores.
5. Retrieved chunks are sorted by relevance score.
6. Re-ranked chunks are returned for the answer-generation stage.

### 3. Model Used

`cross-encoder/ms-marco-MiniLM-L-6-v2`

### 4. Implementation

- Created `ingestion/reranker.py`.
- Implemented Cross-Encoder model loading.
- Implemented query-document pair generation.
- Implemented relevance scoring using `model.predict()`.
- Added sorting based on relevance scores.
- Integrated re-ranking into `ingestion/retriever.py`.
- Prepared retrieval testing to display re-ranked chunks and their relevance scores.

### Implementation Status

The initial Cross-Encoder re-ranking implementation has been added and integrated with the existing Qdrant retrieval pipeline.

The core RAG application and existing retrieval workflow are in place. Testing and before-and-after retrieval evaluation are the remaining steps for validating the re-ranking improvement.
### Key Learning

Qdrant provides fast initial retrieval, while Cross-Encoder re-ranking evaluates the relationship between the complete query and retrieved text to prioritize more relevant chunks.

**Implementation Status:** Initial Cross-Encoder implementation added. Execution validation and before/after retrieval comparison are pending.

### Task 2 – Guardrails

1. Studied LLM hallucinations and the importance of grounding generated answers in retrieved document context.

2. Implemented input validation to reject empty queries.

3. Added a maximum query length of 1000 characters.

4. Added basic filtering for specified inappropriate terms.

5. Introduced a configurable minimum Cross-Encoder relevance threshold.

6. Implemented structured LLM output using Pydantic.

7. Added evidence validation to check whether the returned supporting excerpt exists in the retrieved document context.

8. Added a fallback response for unsupported questions:

"Sorry, I couldn't find this information in the uploaded document." 

9. Tested supported and unsupported queries to check the application's response behavior.

10. Explored LangChain structured output and Guardrails AI as approaches to stronger LLM validation.