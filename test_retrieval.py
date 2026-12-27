from vectorstore.chroma_db import load_vector_store
from rag.retriever import get_retriever

vector_store = load_vector_store()

retriever = get_retriever(vector_store)

question = "What is Java?"

results = retriever.invoke(question)

print("\nRETRIEVED DOCUMENTS\n")

for index, document in enumerate(results, start=1):
    print(f"\nDocument {index}")
    print("Source:", document.metadata.get("source"))
    print("Page:", document.metadata.get("page"))
    print("Content:", document.page_content[:300])
    print("-" * 60)