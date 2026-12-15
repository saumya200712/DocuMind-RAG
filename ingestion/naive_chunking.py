
import os
import uuid
import requests

from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

JINA_API_KEY = os.getenv("JINA_API_KEY")

PDF_PATH = None  # Enter your PDF path when prompted

COLLECTION_NAME = "naive_chunked_documents"
QDRANT_PATH = str(BASE_DIR / "qdrant_data")

CHUNK_SIZE = 100


def load_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def create_naive_chunks(text):
    chunks = [
        text[i:i + CHUNK_SIZE].strip()
        for i in range(0, len(text), CHUNK_SIZE)
    ]

    return [chunk for chunk in chunks if chunk]


def generate_embeddings(chunks):
    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={
            "Authorization": f"Bearer {JINA_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "jina-embeddings-v3",
            "input": chunks,
            "task": "retrieval.passage",
            "embedding_type": "float",
            "normalized": True
        },
        timeout=180
    )

    response.raise_for_status()

    data = response.json()["data"]
    data.sort(key=lambda item: item["index"])

    return [item["embedding"] for item in data]


def store_naive_chunks(chunks):

    client = QdrantClient(path=QDRANT_PATH)

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=1024,
            distance=Distance.COSINE
        )
    )

    # Process in batches to avoid oversized API requests
    batch_size = 64

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        embeddings = generate_embeddings(batch)

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "text": chunk,
                    "chunk_number": start + i + 1,
                    "method": "naive_chunking"
                }
            )
            for i, (chunk, vector) in enumerate(zip(batch, embeddings))
        ]

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )

    client.close()

    print(f"Stored {len(chunks)} naive chunks.")
    print(f"Collection: {COLLECTION_NAME}")


if __name__ == "__main__":

    pdf_path = input("Enter your PDF file path: ").strip().strip('"')

    print("\nLoading PDF...")
    text = load_pdf_text(pdf_path)

    print("Splitting into 100-character chunks...")
    chunks = create_naive_chunks(text)

    print(f"Total naive chunks: {len(chunks)}")

    store_naive_chunks(chunks)

    print("\nNaive chunking pipeline completed!")
