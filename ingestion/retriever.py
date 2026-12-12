
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore


# Use the same embedding model used during storage
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Qdrant configuration
BASE_DIR = Path(__file__).resolve().parents[1]
QDRANT_PATH = str(BASE_DIR / "qdrant_data")

COLLECTION_NAME = "documind_pdf_chunks"


def search_documents(query, k=3):

    # Connect to the existing Qdrant collection
    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        path=QDRANT_PATH
    )

    # Retrieve the most relevant chunks
    results = vector_store.similarity_search(
        query,
        k=k
    )

    return results


if __name__ == "__main__":

    query = input("Ask something about your PDF: ")

    results = search_documents(query)

    for i, result in enumerate(results):

        print(f"\n--- Result {i + 1} ---")
        print(result.page_content)
        print("Metadata:", result.metadata)
