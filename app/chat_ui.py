
import gradio as gr

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# STEP 1: Load our embedding model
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

# STEP 3: Create the chatbot function
def chat(message, history):

    # Search for the three most relevant documents
    results = vector_database.similarity_search_with_score(
        message,
        k=3
    )

    # Prepare the response
    response = "Here is what I found in my knowledge base:\n\n"

    for i, (document, score) in enumerate(results, start=1):
        response += f"**Result {i}**\n"
        response += document.page_content + "\n\n"

    return response


# STEP 4: Create the Gradio chat interface
demo = gr.ChatInterface(
    fn=chat,
    title="DocuMind RAG Assistant",
    description="Ask questions about Artificial Intelligence and Machine Learning.",
    examples=[
        "What is Machine Learning?",
        "Explain Deep Learning.",
        "What is Retrieval Augmented Generation?",
        "Where are embeddings stored?"
    ]
)

# STEP 5: Launch the application
if __name__ == "__main__":
    demo.launch()
