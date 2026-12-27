RELEVANCE_THRESHOLD = 0.45

NORMAL_SEARCH_K = 8
COMPARISON_SEARCH_K = 24
MAX_CHUNKS_PER_DOCUMENT = 4


COMPARISON_KEYWORDS = [
    "difference between",
    "differences between",
    "compare",
    "comparison",
    "versus",
    " vs ",
    "differentiate between"
]


def get_retriever(vector_store):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": NORMAL_SEARCH_K
        }
    )


def is_comparison_question(question):
    if not question:
        return False

    question = question.lower()

    return any(
        keyword in question
        for keyword in COMPARISON_KEYWORDS
    )


def retrieve_documents(retriever, question):
    if not question or not question.strip():
        return []

    if retriever is None:
        raise ValueError(
            "Retriever is not initialized."
        )

    vector_store = retriever.vectorstore
    print("\n--- CHROMADB DEBUG ---")

    print(
        "Collection metadata:",
        vector_store._collection.metadata
    )

    results = vector_store.similarity_search_with_score(
        question,
        k=NORMAL_SEARCH_K
    )

    for index, (document, distance) in enumerate(results, 1):
        print(f"\nResult {index}")
        print(f"Distance: {distance}")
        print(f"Source: {document.metadata.get('source')}")
        print(f"Page: {document.metadata.get('page')}")
        print(f"Content: {document.page_content[:300]}")

    print("--- END CHROMADB DEBUG ---\n")

    is_comparison = is_comparison_question(question)

    search_k = (
        COMPARISON_SEARCH_K
        if is_comparison
        else NORMAL_SEARCH_K
    )

    results = (
        vector_store.similarity_search_with_relevance_scores(
            question,
            k=search_k
        )
    )

    print("\n========== RETRIEVAL DEBUG ==========")
    print(f"Question: {question}")
    print(f"Comparison question: {is_comparison}")
    print(f"Search results: {len(results)}")

    source_documents = {}

    for index, (document, score) in enumerate(results, 1):

        source = document.metadata.get(
            "source",
            "Unknown"
        )

        page = document.metadata.get(
            "page",
            "Unknown"
        )

        print(f"\nResult {index}")
        print(f"Relevance score: {score:.4f}")
        print(f"Source: {source}")
        print(f"Page: {page}")
        print(f"Content: {document.page_content[:500]}")

        if score < RELEVANCE_THRESHOLD:
            print("Status: REJECTED - Below threshold")
            continue

        if is_comparison:

            source_documents.setdefault(
                source,
                []
            )

            if (
                len(source_documents[source])
                < MAX_CHUNKS_PER_DOCUMENT
            ):
                source_documents[source].append(
                    document
                )

        else:
            source_documents.setdefault(
                source,
                []
            )

            source_documents[source].append(
                document
            )

        print("Status: ACCEPTED")

    retrieved_documents = [
        document
        for documents in source_documents.values()
        for document in documents
    ]

    print("\n---------- SUMMARY ----------")
    print(f"Threshold: {RELEVANCE_THRESHOLD}")
    print(f"Retrieved chunks: {len(retrieved_documents)}")
    print(f"Rejected chunks: {len(results) - len(retrieved_documents)}")
    print("====================================\n")

    return retrieved_documents
