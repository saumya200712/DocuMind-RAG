
from langchain_huggingface import HuggingFaceEmbeddings
from data.sample_documents import documents

# Step 1: Load our embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 2: Convert our documents into vectors
vectors = embedding_model.embed_documents(documents)

# Step 3: Display the results
print("Total documents:", len(documents))
print("Total embeddings:", len(vectors))
print("Dimensions of each embedding:", len(vectors[0]))

# Step 4: Display the first embedding
print("\nFirst document:")
print(documents[0])

print("\nIts embedding:")
print(vectors[0])
