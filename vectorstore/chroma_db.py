import hashlib
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from embeddings.embedding_model import get_embedding_model


CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "devdocs_collection"


def generate_chunk_id(document):
    source = document.metadata.get("source", "unknown")
    page = document.metadata.get("page", 0)

    content = (
        f"{source}_{page}_{document.page_content}"
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def load_vector_store():
    embedding_model = get_embedding_model()

    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embedding_model,
        collection_name=COLLECTION_NAME
    )


def create_vector_store(chunks):
    if not chunks:
        raise ValueError(
            "No chunks provided for vector storage."
        )

    vector_store = load_vector_store()

    unique_chunks = {}
    
    for chunk in chunks:
        chunk_id = generate_chunk_id(chunk)

        if chunk_id not in unique_chunks:
            unique_chunks[chunk_id] = chunk

    chunk_ids = list(unique_chunks.keys())

    existing_data = vector_store._collection.get(
        ids=chunk_ids
    )

    existing_ids = set(
        existing_data["ids"]
    )

    new_ids = [
        chunk_id
        for chunk_id in chunk_ids
        if chunk_id not in existing_ids
    ]

    new_chunks = [
        unique_chunks[chunk_id]
        for chunk_id in new_ids
    ]

    if new_chunks:
        vector_store.add_documents(
            documents=new_chunks,
            ids=new_ids
        )

    print(
        f"Total chunks received: {len(chunks)}"
    )

    print(
        f"Unique chunks: {len(unique_chunks)}"
    )

    print(
        f"New chunks added: {len(new_chunks)}"
    )

    print(
        f"Duplicate chunks skipped: "
        f"{len(chunks) - len(new_chunks)}"
    )

    print(
        f"Total records in ChromaDB: "
        f"{vector_store._collection.count()}"
    )

    return vector_store


def get_stored_documents():
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME
        )

    except chromadb.errors.NotFoundError:
        return []

    data = collection.get(
        include=["metadatas"]
    )

    documents = {
        metadata["source"]
        for metadata in data["metadatas"]
        if metadata and metadata.get("source")
    }

    return sorted(documents)


def delete_document(filename):
    vector_store = load_vector_store()

    vector_store._collection.delete(
        where={"source": filename}
    )

    print(
        f"Deleted document: {filename}"
    )

    return vector_store