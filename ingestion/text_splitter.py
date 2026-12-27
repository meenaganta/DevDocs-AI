from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def split_documents(documents):
    if not documents:
        raise ValueError(
            "No documents provided for splitting."
        )

    valid_documents = [
        document
        for document in documents
        if (
            isinstance(document, Document)
            and document.page_content.strip()
        )
    ]

    if not valid_documents:
        raise ValueError(
            "No documents contain readable text."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(
        valid_documents
    )

    if not chunks:
        raise ValueError(
            "No text chunks were generated."
        )

    print(
        f"Total pages: {len(valid_documents)}"
    )

    print(
        f"Total chunks: {len(chunks)}"
    )

    return chunks