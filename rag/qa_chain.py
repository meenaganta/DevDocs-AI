from langchain_groq import ChatGroq
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

from rag.retriever import retrieve_documents
from config import GROQ_API_KEY, GROQ_MODEL


def get_llm():
    if not GROQ_API_KEY:
        raise ValueError(
            "Groq API key is missing. Check your .env file."
        )

    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0.2,
        groq_api_key=GROQ_API_KEY,
        max_retries=2
    )


def get_friendly_error(error):
    status_code = getattr(error, "status_code", None)

    if status_code is None:
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)

    error_message = str(error).lower()

    if (
        status_code == 429
        or "rate_limit_exceeded" in error_message
    ):
        return (
            "Daily AI request limit reached. "
            "Please try again after some time."
        )

    if status_code == 401:
        return (
            "Invalid Groq API key. "
            "Please check your GROQ_API_KEY in the .env file."
        )

    if status_code == 403:
        return (
            "Groq API access denied. "
            "Please check your API key permissions and account settings."
        )

    if status_code in [500, 502, 503, 504]:
        return (
            "Groq service is temporarily unavailable. "
            "Please try again later."
        )

    error_name = type(error).__name__.lower()

    if "connection" in error_name or "timeout" in error_name:
        return (
            "Unable to connect to Groq. "
            "Please check your internet connection and try again."
        )

    return (
        "AI response generation failed. "
        "Please try again later."
    )


def is_followup_question(question):
    question = question.lower().strip()

    followup_patterns = [
        "it ",
        "its ",
        "they ",
        "them ",
        "their ",
        "this ",
        "that ",
        "these ",
        "those ",
        "he ",
        "she ",
        "his ",
        "her ",
        "also ",
        "and ",
        "what about",
        "how about",
        "explain further",
        "tell me more",
        "elaborate",
        "why is that",
        "how does it",
        "what does it",
        "can you explain",
        "give an example",
        "more examples"
    ]

    return any(
        pattern in question
        for pattern in followup_patterns
    )


def contextualize_question(
    question,
    chat_history,
    llm
):
    if not chat_history:
        return question

    if not is_followup_question(question):
        print(
            "Independent question. Contextualization skipped."
        )
        return question

    print(
        "Follow-up question detected. Contextualizing..."
    )

    messages = [
        SystemMessage(
            content="""
            Rewrite the latest user question as a standalone question
            using the conversation history.

            Rules:
            1. Resolve pronouns such as it, they, this and that.
            2. Preserve the original meaning.
            3. Do not answer the question.
            4. Return only the rewritten question.
            """
        )
    ]

    for message in chat_history[-6:]:
        if message["role"] == "user":
            messages.append(
                HumanMessage(
                    content=message["content"]
                )
            )

        elif message["role"] == "assistant":
            messages.append(
                AIMessage(
                    content=message["content"]
                )
            )

    messages.append(
        HumanMessage(content=question)
    )

    try:
        response = llm.invoke(messages)

        if (
            isinstance(response.content, str)
            and response.content.strip()
        ):
            return response.content.strip()

        return question

    except Exception as error:
        print(
            "Question contextualization failed:",
            get_friendly_error(error)
        )

        return question


def answer_question(
    question,
    retriever,
    chat_history=None
):
    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            "Please enter a valid question."
        )

    if retriever is None:
        raise ValueError(
            "Document retriever is not initialized."
        )

    question = question.strip()
    search_question = question
    llm = None

    if chat_history and is_followup_question(question):
        llm = get_llm()

        search_question = contextualize_question(
            question,
            chat_history,
            llm
        )

    print("Original question:", question)
    print("Contextualized question:", search_question)

    try:
        relevant_documents = retrieve_documents(
            retriever,
            search_question
        )

        print("\n--- RETRIEVAL DEBUG ---")
        print("Question:", search_question)
        print("Total chunks:", len(relevant_documents))

        for doc in relevant_documents:
            print(
                "Source:",
                doc.metadata.get("source"),
                "| Page:",
                doc.metadata.get("page")
            )

        print("-----------------------\n")

    except Exception as error:
        raise RuntimeError(
            f"Document retrieval failed: {error}"
        ) from error

    if not relevant_documents:
        return {
            "answer": (
                "I couldn't find relevant information in the "
                "uploaded documentation to answer this question. "
                "Please try asking something related to your uploaded PDFs."
            ),
            "sources": []
        }

    if llm is None:
        llm = get_llm()

    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown')}, "
        f"Page: {doc.metadata.get('page', 'Unknown')}\n"
        f"{doc.page_content}"
        for doc in relevant_documents
    )

    system_prompt = """
    You are DevDocs AI, a technical documentation assistant.

    Answer questions using only the provided documentation context.

    Rules:

    1. Give clear, accurate and well-structured explanations.
    2. Do not invent facts or include unsupported information.
    3. Use the current question as the source of the user's intent.
    4. Use only the provided documentation context as factual evidence.
    5. If the documentation does not contain the answer, clearly say so.
    6. Include code examples only when supported by the documentation.
    7. Distinguish information explicitly stated in the documentation
       from reasonable interpretations.
    8. Do not include inline citations in your answer.
    9. Do not mention PDF filenames or page numbers in your answer.
    10. Source information is displayed separately in the View Sources section.
    11. Do not invent information that is not present in the documentation.
    12. Use clear headings, bullet points and tables when appropriate.
    13. Avoid unnecessary repetition and overly lengthy explanations.
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=f"""
            Documentation Context:

            {context}

            Current Question:

            {search_question}

            Answer using only the documentation context.
            Do not include source citations in the answer.
            """
        )
    ]

    try:
        response = llm.invoke(messages)

    except Exception as error:
        friendly_message = get_friendly_error(error)

        print("Groq API Error:", error)

        raise RuntimeError(friendly_message) from error

    answer = response.content

    if isinstance(answer, list):
        answer = "\n".join(
            str(item) for item in answer
        )
    elif not isinstance(answer, str):
        answer = str(answer)

    if not answer.strip():
        raise RuntimeError(
            "The AI returned an empty response. Please try again."
        )

    return {
        "answer": answer,
        "sources": relevant_documents
    }