
import os
import requests

from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient


BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

JINA_API_KEY = os.getenv("JINA_API_KEY")

QDRANT_PATH = str(BASE_DIR / "qdrant_data")
COLLECTION_NAME = "late_chunked_documents"


def embed_query(query):

    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={
            "Authorization": f"Bearer {JINA_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "jina-embeddings-v3",
            "input": [query],
            "task": "retrieval.query",
            "embedding_type": "float",
            "normalized": True
        },
        timeout=60
    )

    response.raise_for_status()

    return response.json()["data"][0]["embedding"]


def search_late_chunks(query, k=5):

    query_vector = embed_query(query)

    client = QdrantClient(path=QDRANT_PATH)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=k,
        with_payload=True
    )

    client.close()

    return results.points


if __name__ == "__main__":

    question = input("Ask a question about your PDF: ")

    results = search_late_chunks(question)

    print("\nLate Chunking Search Results:")

    for i, result in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print("Score:", result.score)
        print("Text:", result.payload["text"])
