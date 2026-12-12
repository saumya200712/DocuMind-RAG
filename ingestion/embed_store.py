
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore


# STEP 1: Load the embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# STEP 2: Define local Qdrant storage
BASE_DIR = Path(__file__).resolve().parents[1]
QDRANT_PATH = str(BASE_DIR / "qdrant_data")

COLLECTION_NAME = "documind_pdf_chunks"


# STEP 3: Convert chunks into embeddings
def store_chunks(chunks):

    if not chunks:
        raise ValueError("No document chunks received.")

    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embedding_model,
        path=QDRANT_PATH,
        collection_name=COLLECTION_NAME,
        force_recreate=True
    )

    return vector_store
