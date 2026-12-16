
from sentence_transformers import CrossEncoder

# Cross-Encoder model
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Load model only when needed
_reranker = None


def get_reranker():
    global _reranker

    if _reranker is None:
        print("Loading Cross-Encoder model...")
        _reranker = CrossEncoder(MODEL_NAME)

    return _reranker


def rerank_documents(query, documents, top_n=None):

    if not documents:
        return []

    model = get_reranker()

    # Create query-document pairs
    pairs = [
        (query, document.page_content)
        for document in documents
    ]

    # Calculate relevance scores
    scores = model.predict(pairs)

    # Combine documents with their scores
    ranked_results = list(zip(documents, scores))

    # Sort by relevance score (highest first)
    ranked_results.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    if top_n is not None:
        ranked_results = ranked_results[:top_n]

    # Attach scores to document metadata
    results = []

    for document, score in ranked_results:
        document.metadata["rerank_score"] = float(score)
        results.append(document)

    return results
