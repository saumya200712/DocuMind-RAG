
from langchain_community.document_loaders import PyPDFLoader


def load_pdf(file_path):
    """
    Load a PDF and extract its text page by page.
    """

    loader = PyPDFLoader(file_path)

    pages = loader.load()

    print(f"Successfully loaded {len(pages)} pages!")

    return pages


if __name__ == "__main__":

    pdf_path = input("Enter the PDF file path: ").strip().strip('"')

    documents = load_pdf(pdf_path)

    for i, page in enumerate(documents):

        print(f"\n--- Page {i + 1} ---")

        print(page.page_content[:500])

        print("Metadata:", page.metadata)
