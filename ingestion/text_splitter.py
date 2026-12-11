
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):

    # Step 1: Create the text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        add_start_index=True
    )

    # Step 2: Split the documents into smaller chunks
    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    return chunks


if __name__ == "__main__":

    from ingestion.pdf_loader import load_pdf

    pdf_path = input("Enter PDF file path: ").strip().strip('"')

    documents = load_pdf(pdf_path)

    chunks = split_documents(documents)

    for i, chunk in enumerate(chunks[:5]):

        print(f"\n--- Chunk {i + 1} ---")

        print(chunk.page_content)

        print("Metadata:", chunk.metadata)
