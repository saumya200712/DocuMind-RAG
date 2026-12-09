
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

from data.sample_documents import documents

# STEP 1: Load our embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# STEP 2: Convert our text into Document objects
document_objects = [
    Document(
        page_content=text,
        metadata={"source": "sample_knowledge_base"}
    )
    for text in documents
]

# STEP 3: Create a local Qdrant vector database
vector_database = QdrantVectorStore.from_documents(
    documents=document_objects,
    embedding=embedding_model,
    path="./qdrant_data",
    collection_name="aiml_knowledge",
    force_recreate=True
)

# STEP 4: Display confirmation
print("Documents successfully stored in Qdrant!")
print("Total documents stored:", len(document_objects))
print("Collection name: aiml_knowledge")
