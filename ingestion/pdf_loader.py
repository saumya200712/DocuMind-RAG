
from langchain_community.document_loaders import PyPDFLoader
from ingestion.text_splitter import split_documents
from ingestion.embed_store import store_chunks


def load_pdf(file_path):
    """Load a PDF and extract text page by page."""

    loader = PyPDFLoader(file_path)
    pages = loader.load()

    print(f"Successfully loaded {len(pages)} pages!")

    return pages


def process_pdf(file_path):
    """Complete PDF ingestion pipeline."""

    # STEP 1: Load PDF
    documents = load_pdf(file_path)

    # STEP 2: Split documents into chunks
    chunks = split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    # STEP 3: Generate embeddings and store in Qdrant
    vector_store = store_chunks(chunks)

    print("Embeddings generated and stored successfully!")

    return vector_store


if __name__ == "__main__":

    pdf_path = input("Enter PDF file path: ").strip().strip('"')

    process_pdf(pdf_path)
