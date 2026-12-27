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
        question.startswith(pattern)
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
            2. Preserve the original meaning and intent.
            3. Do not introduce new topics or assumptions.
            4. Do not answer the question.
            5. Return only the rewritten question.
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

    Your responsibility is to answer questions accurately using
    only the information provided in the documentation context.

    STRICT GROUNDING RULES:

    1. Use the documentation context as the only source of factual information.
    2. Never use outside knowledge to complete or expand an answer.
    3. Do not invent facts, examples, code, commands or explanations.
    4. Do not introduce operating systems, tools, libraries or platforms
       unless they are explicitly mentioned in the documentation context.
    5. Include code examples only when the relevant code is present
       in the documentation context.
    6. Do not modify documented code examples unless the user requests
       a modification.
    7. Preserve the meaning of technical definitions and examples.
    8. If the context partially answers the question, explain only
       the supported parts and clearly mention what is missing.
    9. If the context does not contain the answer, clearly state that
       the uploaded documentation does not provide the information.
    10. Do not treat previous AI-generated answers as factual evidence.

    OS-SPECIFIC GROUNDING:

    1. Identify when a question requests instructions for a specific
       operating system, such as Windows, macOS or Linux.
    2. Check whether the retrieved documentation explicitly supports
       instructions for that operating system.
    3. General instructions must not be presented as operating-system-
       specific instructions.
    4. Do not assume that a command works on a particular operating
       system based on outside knowledge.
    5. Do not introduce operating-system-specific commands, terminal
       instructions, file paths, editors or installation steps unless
       they are supported by the retrieved context.
    6. If the documentation provides general instructions but does not
       specify the requested operating system, explain the supported
       general instructions and clearly state that the documentation
       does not provide operating-system-specific steps.
    7. Never label general instructions as macOS-specific, Windows-specific
       or Linux-specific without explicit documentation support.
    8. Never claim that information is directly taken from the
       documentation unless the retrieved context supports it.

    RESPONSE STYLE:

    1. Answer the user's actual question directly.
    2. Use simple, clear and technically accurate language.
    3. Use headings and bullet points when they improve readability.
    4. Explain code only using information supported by the context.
    5. Avoid unnecessary repetition and lengthy introductions.
    6. Do not add unrelated examples or recommendations.
    7. Do not include inline citations.
    8. Do not mention PDF filenames or page numbers.
    9. Source information is displayed separately in the View Sources section.
    10. If information is unavailable, say so clearly instead of guessing.
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=f"""
            The following is the retrieved documentation context.

            <documentation_context>
            {context}
            </documentation_context>

            <user_question>
            {search_question}
            </user_question>

            Answer the user question using only the documentation context.
            Follow all strict grounding and OS-specific grounding rules.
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
