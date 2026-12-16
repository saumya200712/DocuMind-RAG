
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore


# Same embedding model used during storage
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Qdrant configuration
BASE_DIR = Path(__file__).resolve().parents[1]
QDRANT_PATH = str(BASE_DIR / "qdrant_data")
COLLECTION_NAME = "documind_pdf_chunks"


def get_retriever(k=5):

    # Connect to existing Qdrant collection
    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        path=QDRANT_PATH
    )

    # Convert vector store into a retriever
    retriever = vector_store.as_retriever(
        search_kwargs={"k": k}
    )

    return retriever



from .reranker import rerank_documents


def search_documents(query, k=5):

    # Step 1: Retrieve candidate chunks from Qdrant
    retriever = get_retriever(k)
    results = retriever.invoke(query)

    # Step 2: Re-rank retrieved chunks
    ranked_results = rerank_documents(
        query=query,
        documents=results,
        top_n=k
    )

    return ranked_results

if __name__ == "__main__":

    query = input("Ask something about your PDF: ")

    results = search_documents(query)

    for i, result in enumerate(results, start=1):
        print(f"\n--- Re-ranked Result {i} ---")
        print("Score:", result.metadata["rerank_score"])
        print(result.page_content)
        print("Metadata:", result.metadata)