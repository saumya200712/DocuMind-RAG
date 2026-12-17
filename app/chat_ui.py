
import os
import re
import gradio as gr

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq

from ingestion.retriever import search_documents


# =====================================
# ENVIRONMENT CONFIGURATION
# =====================================

load_dotenv()


# =====================================
# LLM CONFIGURATION
# =====================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# =====================================
# STRUCTURED OUTPUT MODEL
# =====================================

class DocuMindAnswer(BaseModel):
    answer: str = Field(
        description="The answer based only on the document context."
    )

    supported: bool = Field(
        description="Whether the document context supports the answer."
    )

    evidence: str = Field(
        description="An exact supporting excerpt copied from the context. "
                    "Use an empty string if the answer is unsupported."
    )


structured_llm = llm.with_structured_output(DocuMindAnswer)


# =====================================
# INPUT GUARDRAILS
# =====================================

MAX_QUERY_LENGTH = 1000

BLOCKED_TERMS = [
    "fuck",
    "shit",
    "bitch",
    "motherfucker"
]


def validate_input(message):

    if not message or not message.strip():
        return False, "Please enter a question."

    cleaned_message = message.strip()

    if len(cleaned_message) > MAX_QUERY_LENGTH:
        return False, "Your question is too long. Please keep it under 1000 characters."

    words = cleaned_message.lower().split()

    for term in BLOCKED_TERMS:
        if term in words:
            return False, "Your query contains inappropriate language. Please ask respectfully."

    return True, cleaned_message


# =====================================
# GROUNDING CONFIGURATION
# =====================================

MIN_RERANK_SCORE = float(
    os.getenv("MIN_RERANK_SCORE", "0.0")
)

FALLBACK_RESPONSE = (
    "Sorry, I couldn't find this information "
    "in the uploaded document."
)


# =====================================
# EVIDENCE VALIDATION
# =====================================

def normalize_text(text):
    return re.sub(r"\s+", " ", text).strip()


def validate_evidence(evidence, context):

    if not evidence or not evidence.strip():
        return False

    normalized_evidence = normalize_text(evidence)
    normalized_context = normalize_text(context)

    return normalized_evidence in normalized_context


# =====================================
# GROUNDED RAG CHATBOT
# =====================================

PROMPT_TEMPLATE = """
You are DocuMind, an AI document assistant.

Answer the user's question using ONLY the provided document context.

Rules:
1. Never use outside knowledge.
2. Never invent facts.
3. If the answer is not supported, set supported to false.
4. If supported is true, provide an exact excerpt copied
   word-for-word from the document context as evidence.
5. If unsupported, provide an empty evidence string.
6. Keep the answer clear and concise.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""


def chat(message, history):

    # Step 1: Validate input
    is_valid, result = validate_input(message)

    if not is_valid:
        return result

    query = result

    try:
        # Step 2: Retrieve and re-rank documents
        documents = search_documents(query, k=5)

        # Step 3: Check retrieved documents
        if not documents:
            return FALLBACK_RESPONSE

        # Step 4: Check Cross-Encoder relevance score
        best_score = documents[0].metadata.get("rerank_score")

        if best_score is None:
            return FALLBACK_RESPONSE

        if float(best_score) < MIN_RERANK_SCORE:
            return FALLBACK_RESPONSE

        # Step 5: Prepare context
        context = "\n\n".join(
            document.page_content
            for document in documents
        )

        # Step 6: Generate structured response
        prompt = PROMPT_TEMPLATE.format(
            context=context,
            question=query
        )

        response = structured_llm.invoke(prompt)

        # Step 7: Check model's support decision
        if not response.supported:
            return FALLBACK_RESPONSE

        # Step 8: Independently check evidence against context
        evidence_is_valid = validate_evidence(
            response.evidence,
            context
        )

        if not evidence_is_valid:
            return FALLBACK_RESPONSE

        # Step 9: Return validated answer
        return response.answer

    except Exception as error:
        print("DocuMind validation error:", error)
        return "Sorry, I couldn't process and validate that answer. Please try again."


# =====================================
# GRADIO INTERFACE
# =====================================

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
