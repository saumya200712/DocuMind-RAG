
from ingestion.retriever import search_documents

# Replace these with questions based on your uploaded PDF
test_queries = [
    "What is Machine Learning?",
    "Explain Deep Learning.",
    "What is Retrieval Augmented Generation?",
    "Who is the President of Mars?",
    "What is the company's annual revenue?"
]

for query in test_queries:

    print("\n" + "=" * 60)
    print("QUERY:", query)

    results = search_documents(query, k=5)

    if not results:
        print("No documents retrieved.")
        continue

    for i, doc in enumerate(results, start=1):
        score = doc.metadata.get("rerank_score")

        print(f"\nResult {i}")
        print("Score:", score)
        print("Content:", doc.page_content[:250])
