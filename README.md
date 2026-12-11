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

