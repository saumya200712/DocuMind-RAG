# DocuMind-RAG
An AI-powered document assistant built using Retrieval-Augmented Generation (RAG). Upload PDFs, ask questions in natural language, and receive context-aware answers grounded in your documents using LangChain, OpenAI, embeddings, and Qdrant vector database.


## Week 2 – Task 2: Document Ingestion Pipeline

### Day 1: PDF Processing

Implemented:
- PDF upload interface using Gradio.
- PDF text extraction using LangChain PyPDFLoader.
- Text splitting using RecursiveCharacterTextSplitter.
- Chunk size: 500 characters.
- Chunk overlap: 50 characters.
- Metadata preservation for document chunks.

### Testing Results
- Successfully uploaded a 9-page PDF.
- Extracted document text.
- Generated 29 text chunks.
- Displayed extracted chunks through Gradio.

### Files Created
- ingestion/pdf_loader.py
- ingestion/text_splitter.py
- app/pdf_upload.py

## Document Ingestion Pipeline

The Document Ingestion Pipeline allows users to upload PDF documents and convert their content into searchable vector embeddings.

### Workflow

1. **PDF Loading:** Reads uploaded PDF documents and extracts their text.
2. **Text Chunking:** Splits extracted text into smaller chunks using Recursive Character Text Splitter.
3. **Embedding Generation:** Converts text chunks into numerical vectors using `sentence-transformers/all-MiniLM-L6-v2`.
4. **Vector Storage:** Stores embeddings and associated metadata in a local Qdrant vector database.
5. **Semantic Retrieval:** Retrieves the most relevant document chunks based on a user's query.
6. **Answer Generation:** Uses a Groq-powered language model to generate answers using retrieved document context.

### Technologies Used

- Python
- LangChain
- Gradio
- HuggingFace Sentence Transformers
- Qdrant
- Groq
- PyPDF

### Current Progress

PDF loading, text extraction, chunking, embedding generation, and Qdrant storage have been implemented. Retrieval and LLM-based answer generation are being integrated and tested.

## Task 3: Retrieval-Augmented Generation and Late Chunking

### 1. Retrieval-Augmented Generation (RAG)

RAG combines information retrieval with Large Language Models (LLMs).

Instead of relying only on the LLM's internal knowledge, the system retrieves relevant information from an external knowledge base and uses it as context to generate answers.

**Workflow:**

1. User submits a question.
2. The retriever searches Qdrant for relevant document chunks.
3. The top 5 chunks are retrieved.
4. Retrieved context and the user's question are passed to the LLM.
5. The LLM generates a context-aware answer.

**Key Components:**
- Qdrant: Vector database for storing and retrieving embeddings.
- Retriever: Finds relevant document chunks.
- RetrievalQA: Connects retrieval with question answering.
- Groq: Provides LLM inference and answer generation.

### 2. Naive Chunking

Naive chunking divides a document into smaller pieces before generating embeddings.

**Limitations:**
- Important context can be separated across chunks.
- Sentences or paragraphs may be split in the middle.
- Retrieval may return incomplete information.
- The LLM may generate confusing or incomplete answers.

### 3. Late Chunking

Late Chunking is an embedding technique that preserves broader context when creating embeddings for smaller text chunks.

Instead of embedding every small chunk independently, the embedding model first processes a larger text context and produces contextual token embeddings. These token embeddings are then pooled to create embeddings for smaller chunks.

**Curriculum Configuration:**

| Parameter | Value |
|---|---:|
| Larger context | 6,000 tokens |
| Smaller chunks | 1,000 tokens |
| Chunk overlap | 100 tokens |
| Embedding approach | Contextual token embeddings |

**Workflow:**

1. Process larger text contexts using a suitable token-level embedding model.
2. Generate contextual token embeddings.
3. Divide the contextualized text into smaller chunks.
4. Pool token embeddings belonging to each smaller chunk.
5. Store smaller chunks, embeddings and metadata separately in Qdrant.

### 4. Naive Chunking vs Late Chunking

| Feature | Naive Chunking | Late Chunking |
|---|---|---|
| Splitting | Before embedding | After contextual encoding |
| Embeddings | Independent chunk embeddings | Contextual chunk embeddings |
| Context preservation | Limited across boundaries | Better surrounding context |
| Complexity | Lower | Higher |
| Retrieval | Can lose context | Can improve context-dependent retrieval |

### 5. Performance Comparison

The curriculum proposes comparing both approaches using the same questions:

- Naive splitting: 100-character chunks.
- Late chunking: 6,000-token context, re-chunked into 1,000-token chunks with 100-token overlap.

The expected observation is that late chunking can provide more complete, context-rich answers when information is spread across multiple parts of a document.

### Key Learning

Late Chunking improves the contextual information represented in chunk embeddings. This can improve semantic retrieval in RAG systems, although answer quality also depends on retrieval, prompting and the LLM.

### Implementation Status

The RAG and Late Chunking concepts have been studied. The complete Late Chunking implementation and performance comparison remain to be validated.
