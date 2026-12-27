RELEVANCE_DISTANCE_GAP = 0.30

NORMAL_SEARCH_K = 24
COMPARISON_SEARCH_K = 24

MAX_CHUNKS_PER_DOCUMENT = 4
MAX_NORMAL_CHUNKS_PER_DOCUMENT = 12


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

    comparison_question = is_comparison_question(
        question
    )

    search_k = (
        COMPARISON_SEARCH_K
        if comparison_question
        else NORMAL_SEARCH_K
    )

    results = (
        vector_store.similarity_search_with_score(
            question,
            k=search_k
        )
    )

    if not results:
        return []

    best_distance = min(
        distance
        for _, distance in results
    )

    maximum_distance = (
        best_distance + RELEVANCE_DISTANCE_GAP
    )

    source_documents = {}

    print("\n========== RETRIEVAL DEBUG ==========")
    print(f"Question: {question}")
    print(f"Comparison question: {comparison_question}")
    print(f"Search results: {len(results)}")
    print(f"Best L2 distance: {best_distance:.4f}")
    print(f"Maximum accepted distance: {maximum_distance:.4f}")

    for index, (document, distance) in enumerate(
        results,
        1
    ):

        source = document.metadata.get(
            "source",
            "Unknown"
        )

        page = document.metadata.get(
            "page",
            "Unknown"
        )

        print(
            f"\nResult {index} | "
            f"Distance: {distance:.4f} | "
            f"Page: {page}"
        )

        if distance > maximum_distance:
            print("Status: REJECTED - Distance too high")
            continue

        source_documents.setdefault(
            source,
            []
        )

        max_chunks = (
            MAX_CHUNKS_PER_DOCUMENT
            if comparison_question
            else MAX_NORMAL_CHUNKS_PER_DOCUMENT
        )

        if len(source_documents[source]) >= max_chunks:
            print("Status: REJECTED - Document chunk limit")
            continue

        source_documents[source].append(
            document
        )

        print("Status: ACCEPTED")
        print(f"Content: {document.page_content[:300]}")

    retrieved_documents = [
        document
        for documents in source_documents.values()
        for document in documents
    ]

    print("\n---------- SUMMARY ----------")
    print(f"Retrieved chunks: {len(retrieved_documents)}")
    print(
        f"Rejected chunks: "
        f"{len(results) - len(retrieved_documents)}"
    )
    print("====================================\n")

    return retrieved_documents
