

import os
import requests

from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

JINA_API_KEY = os.getenv("JINA_API_KEY")
QDRANT_PATH = str(BASE_DIR / "qdrant_data")

COLLECTIONS = [
    "naive_chunked_documents",
    "late_chunked_documents"
]


def embed_query(question):

    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={
            "Authorization": f"Bearer {JINA_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "jina-embeddings-v3",
            "input": [question],
            "task": "retrieval.query",
            "embedding_type": "float",
            "normalized": True
        },
        timeout=60
    )

    response.raise_for_status()
    return response.json()["data"][0]["embedding"]


def compare(question):

    query_vector = embed_query(question)
    client = QdrantClient(path=QDRANT_PATH)

    for collection in COLLECTIONS:

        print("\n" + "=" * 60)
        print("COLLECTION:", collection)
        print("=" * 60)

        results = client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=3,
            with_payload=True
        )

        for i, result in enumerate(results.points, start=1):

            print(f"\nResult {i}")
            print("Score:", round(result.score, 4))
            print("Text:", result.payload["text"])

    client.close()


if __name__ == "__main__":

    question = input("Enter a question about your PDF: ")

    compare(question)

