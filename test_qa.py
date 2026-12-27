from vectorstore.chroma_db import load_vector_store
from rag.retriever import get_retriever
from rag.qa_chain import answer_question
from utils.citations import get_source_citations

vector_store = load_vector_store()

retriever = get_retriever(vector_store)

question = "Who invented Python and what is its latest version?"

result = answer_question(question, retriever)

print("\nQUESTION:")
print(question)

print("\nAI GENERATED ANSWER:")
print(result["answer"])

print("\nSOURCE CITATIONS:")

citations = get_source_citations(result["sources"])

for citation in citations:
    print(
        f"{citation['filename']} - Page {citation['page']}"
    )