
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# STEP 1: Load the same embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# STEP 2: Connect to our existing Qdrant database
client = QdrantClient(path="./qdrant_data")

vector_database = QdrantVectorStore(
    client=client,
    collection_name="aiml_knowledge",
    embedding=embedding_model
)

# STEP 3: Ask a question
query = input("Enter your question: ")

# STEP 4: Perform semantic search
results = vector_database.similarity_search_with_score(
    query,
    k=3
)

# STEP 5: Display retrieved documents
print("\nRelevant results:\n")

for i, (document, score) in enumerate(results, start=1):
    print(f"Result {i}")
    print("Text:", document.page_content)
    print("Similarity score:", score)
    print("-" * 50)

# STEP 6: Close database connection
client.close()
