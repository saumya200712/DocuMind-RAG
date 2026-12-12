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
