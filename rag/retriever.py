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

    if is_comparison_question(question):

        results = (
            vector_store.similarity_search_with_relevance_scores(
                question,
                k=COMPARISON_SEARCH_K
            )
        )

        source_documents = {}

        for document, score in results:

            if score < RELEVANCE_THRESHOLD:
                continue

            source = document.metadata.get(
                "source",
                "Unknown"
            )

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

        return [
            document
            for documents in source_documents.values()
            for document in documents
        ]

    results = (
        vector_store.similarity_search_with_relevance_scores(
            question,
            k=NORMAL_SEARCH_K
        )
    )

    return [
        document
        for document, score in results
        if score >= RELEVANCE_THRESHOLD
    ]