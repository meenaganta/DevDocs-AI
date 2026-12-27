def get_source_citations(documents):
    citations = []
    seen = set()

    for document in documents:
        filename = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", "Unknown")

        key = (filename, page)

        if key not in seen:
            citations.append({
                "filename": filename,
                "page": page
            })

            seen.add(key)

    return citations