
import gradio as gr
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from ingestion.retriever import search_documents

# Load API key from .env
load_dotenv()

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    reasoning_format="hidden"
)

# Generate an answer using retrieved PDF chunks
def chat(message, history):

    documents = search_documents(message, k=3)

    if not documents:
        return "I couldn't find relevant information in the uploaded documents."

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    system_prompt = """
    You are DocuMind, an AI assistant.
    Answer the user's question using ONLY the provided document context.
    If the answer is not present in the context, clearly say so.
    Give clear and easy-to-understand answers.
    """

    response = llm.invoke([
        ("system", system_prompt),
        ("human", f"Document context:\n{context}\n\nQuestion: {message}")
    ])

    return response.content


# Gradio interface
demo = gr.ChatInterface(
    fn=chat,
    title="DocuMind RAG Assistant",
    description="Ask questions about your uploaded PDF documents.",
    examples=[
        "What is Machine Learning?",
        "Explain Deep Learning.",
        "What is Retrieval Augmented Generation?",
        "Where are embeddings stored?"
    ]
)

if __name__ == "__main__":
    demo.launch()
