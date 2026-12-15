
import os
import uuid
import requests

from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from transformers import AutoTokenizer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)


# Load project environment variables
BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

JINA_API_KEY = os.getenv("JINA_API_KEY")

if not JINA_API_KEY:
    raise ValueError("JINA_API_KEY missing from .env")


# Configuration
MODEL_NAME = "jina-embeddings-v3"
COLLECTION_NAME = "late_chunked_documents"

LARGE_CONTEXT_SIZE = 6000
SMALL_CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

QDRANT_PATH = str(BASE_DIR / "qdrant_data")

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "jinaai/jina-embeddings-v3",
    trust_remote_code=True
)


def load_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)

    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")

    text = "\n".join(pages)

    if not text.strip():
        raise ValueError("No extractable text found in this PDF.")

    return text


def create_late_chunks(text):
    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    contexts = []

    for context_start in range(
        0, len(token_ids), LARGE_CONTEXT_SIZE
    ):
        context_tokens = token_ids[
            context_start:context_start + LARGE_CONTEXT_SIZE
        ]

        segments = []

        step = SMALL_CHUNK_SIZE - CHUNK_OVERLAP

        for start in range(0, len(context_tokens), step):
            chunk_tokens = context_tokens[
                start:start + SMALL_CHUNK_SIZE
            ]

            if not chunk_tokens:
                continue

            chunk_text = tokenizer.decode(chunk_tokens).strip()

            if chunk_text:
                segments.append(chunk_text)

            if start + SMALL_CHUNK_SIZE >= len(context_tokens):
                break

        if segments:
            contexts.append(segments)

    return contexts


def get_jina_embeddings(segments):

    url = "https://api.jina.ai/v1/embeddings"

    headers = {
        "Authorization": f"Bearer {JINA_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL_NAME,
        "input": segments,
        "task": "retrieval.passage",
        "late_chunking": True,
        "embedding_type": "float",
        "normalized": True
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    data = response.json()["data"]

    # Preserve the original input order
    data.sort(key=lambda item: item["index"])

    return [item["embedding"] for item in data]


def store_late_chunks(contexts):

    client = QdrantClient(path=QDRANT_PATH)

    # Recreate only our separate Late Chunking collection
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=1024,
            distance=Distance.COSINE
        )
    )

    points = []
    total_chunks = 0

    for context_number, segments in enumerate(contexts, start=1):

        print(
            f"Generating contextual embeddings for "
            f"context {context_number}..."
        )

        embeddings = get_jina_embeddings(segments)

        if len(embeddings) != len(segments):
            raise ValueError("Embedding count does not match chunk count.")

        for chunk_number, (chunk, vector) in enumerate(
            zip(segments, embeddings), start=1
        ):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "text": chunk,
                        "context_number": context_number,
                        "chunk_number": chunk_number,
                        "method": "late_chunking"
                    }
                )
            )

        total_chunks += len(segments)

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(f"\nTotal late chunks stored: {total_chunks}")
    print(f"Qdrant collection: {COLLECTION_NAME}")

    client.close()


if __name__ == "__main__":

    pdf_path = input("Enter your PDF file path: ").strip().strip('"')

    print("\nLoading PDF...")
    document_text = load_pdf_text(pdf_path)

    print("Creating 6000-token contexts and 1000-token chunks...")
    contexts = create_late_chunks(document_text)

    print(f"Total large contexts: {len(contexts)}")
    print(
        "Total smaller chunks:",
        sum(len(context) for context in contexts)
    )

    store_late_chunks(contexts)

    print("\nLate Chunking pipeline completed!")
