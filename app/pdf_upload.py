
import gradio as gr

from ingestion.pdf_loader import load_pdf
from ingestion.text_splitter import split_documents


def process_pdf(file_path):

    if file_path is None:
        return "Please upload a PDF first.", ""

    try:
        # Step 1: Load the PDF
        documents = load_pdf(file_path)

        # Step 2: Split the extracted text
        chunks = split_documents(documents)

        # Step 3: Prepare a preview
        preview = ""

        for i, chunk in enumerate(chunks[:5]):

            preview += f"\n--- Chunk {i + 1} ---\n"
            preview += chunk.page_content
            preview += f"\nMetadata: {chunk.metadata}\n"

        status = (
            f"PDF processed successfully!\n"
            f"Pages extracted: {len(documents)}\n"
            f"Total chunks created: {len(chunks)}"
        )

        return status, preview

    except Exception as e:
        return f"Error processing PDF: {str(e)}", ""


# Create Gradio interface
with gr.Blocks(title="DocuMind PDF Ingestion") as demo:

    gr.Markdown("# DocuMind – PDF Ingestion")
    gr.Markdown("Upload a PDF to extract text and create chunks.")

    pdf_file = gr.File(
        label="Upload your PDF",
        file_types=[".pdf"],
        type="filepath"
    )

    process_button = gr.Button("Process PDF")

    status_output = gr.Textbox(
        label="Processing Status",
        lines=3
    )

    preview_output = gr.Textbox(
        label="Extracted Text Chunks",
        lines=15
    )

    process_button.click(
        fn=process_pdf,
        inputs=pdf_file,
        outputs=[status_output, preview_output]
    )


if __name__ == "__main__":
    demo.launch(server_port=7861)
