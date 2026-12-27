import streamlit as st
from pathlib import Path

from ingestion.pdf_loader import load_pdfs
from ingestion.text_splitter import split_documents
from vectorstore.chroma_db import (
    create_vector_store,
    load_vector_store,
    get_stored_documents,
    delete_document
)
from rag.retriever import get_retriever
from rag.qa_chain import answer_question
from utils.citations import get_source_citations
from utils.chat_storage import (
    load_chat_history,
    save_chat_history,
    clear_chat_history
)


st.set_page_config(
    page_title="DevDocs AI",
    page_icon="📚",
    layout="wide"
)

DOCUMENTS_DIR = Path("documents")
DOCUMENTS_DIR.mkdir(exist_ok=True)


def load_css():
    css_path = Path("style.css")

    if css_path.exists():
        with open(css_path, encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )


def refresh_documents():
    st.session_state.processed_documents = (
        get_stored_documents()
    )


def display_errors(errors):
    for error in errors:
        st.warning(error)


load_css()

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "chat_history" not in st.session_state:
    try:
        st.session_state.chat_history = load_chat_history()
    except Exception:
        st.session_state.chat_history = []

if "processed_documents" not in st.session_state:
    try:
        refresh_documents()
    except Exception as error:
        st.session_state.processed_documents = []
        st.session_state.retriever = None
        st.error(
            f"Document initialization failed: {error}"
        )


st.markdown(
    '<div class="main-title">📚 DevDocs AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-subtitle">'
    'Your AI-powered technical documentation assistant.'
    '</div>',
    unsafe_allow_html=True
)

total_documents = len(
    st.session_state.processed_documents
)

total_questions = sum(
    1
    for message in st.session_state.chat_history
    if message.get("role") == "user"
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "📚 Documents",
        total_documents
    )

with col2:
    st.metric(
        "💬 Questions Asked",
        total_questions
    )


st.divider()

st.sidebar.header("📄 Document Management")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


if st.sidebar.button(
    "Process Documents",
    use_container_width=True
):

    if not uploaded_files:
        st.sidebar.warning(
            "Please upload at least one PDF."
        )

    else:

        processed_names = set(
            st.session_state.processed_documents
        )

        new_files = [
            file for file in uploaded_files
            if file.name not in processed_names
        ]

        if not new_files:
            st.sidebar.info(
                "All uploaded documents are already processed."
            )

        else:

            saved_files = []

            try:
                for uploaded_file in new_files:

                    if uploaded_file.size == 0:
                        st.sidebar.warning(
                            f"{uploaded_file.name}: Empty file."
                        )
                        continue

                    file_path = (
                        DOCUMENTS_DIR / uploaded_file.name
                    )

                    with open(file_path, "wb") as file:
                        file.write(
                            uploaded_file.getbuffer()
                        )

                    saved_files.append(
                        uploaded_file.name
                    )

                if not saved_files:
                    st.sidebar.error(
                        "No valid files were uploaded."
                    )

                else:

                    with st.container():

                        st.subheader(
                            "📄 Processing Documents"
                        )

                        progress_text = st.empty()
                        progress_bar = st.progress(0)

                        def update_progress(
                            current,
                            total,
                            filename,
                            status
                        ):
                            percentage = (
                                current / total
                                if total > 0
                                else 0
                            )

                            progress_bar.progress(
                                min(percentage, 1.0)
                            )

                            progress_text.markdown(
                                f"**{filename}**  \n"
                                f"{status}  \n"
                                f"Pages processed: "
                                f"{current}/{total} "
                                f"({percentage * 100:.1f}%)"
                            )

                        documents, errors = load_pdfs(
                            selected_files=saved_files,
                            progress_callback=update_progress
                        )

                        display_errors(errors)

                        if not documents:

                            for filename in saved_files:
                                file_path = (
                                    DOCUMENTS_DIR / filename
                                )

                                if file_path.exists():
                                    file_path.unlink()

                            st.error(
                                "No readable documents were found. "
                                "Please check the uploaded PDFs."
                            )

                        else:

                            valid_names = {
                                doc.metadata.get("source")
                                for doc in documents
                            }

                            invalid_names = (
                                set(saved_files) - valid_names
                            )

                            for filename in invalid_names:
                                file_path = (
                                    DOCUMENTS_DIR / filename
                                )

                                if file_path.exists():
                                    file_path.unlink()

                            status_text = st.empty()

                            status_text.info(
                                "Splitting document text..."
                            )

                            chunks = split_documents(
                                documents
                            )

                            if not chunks:
                                raise ValueError(
                                    "No text chunks were generated."
                                )

                            status_text.info(
                                "Creating embeddings and updating vector database..."
                            )

                            vector_store = create_vector_store(
                                chunks
                            )

                            st.session_state.retriever = (
                                get_retriever(vector_store)
                            )

                            refresh_documents()

                            st.session_state.chat_history = []
                            clear_chat_history()

                            status_text.success(
                                "Documents successfully processed!"
                            )

                            progress_bar.progress(1.0)

                            st.success(
                                f"Successfully processed "
                                f"{len(valid_names)} PDF(s)!"
                            )

                    st.rerun()

            except Exception as error:

                st.sidebar.error(
                    "Document processing failed."
                )

                st.error(
                    f"Processing error: {error}"
                )


st.sidebar.divider()

st.sidebar.subheader(
    "📚 Processed Documents"
)

processed_documents = (
    st.session_state.processed_documents
)

if processed_documents:

    for filename in processed_documents:
        st.sidebar.write(
            f"📄 {filename}"
        )

    document_to_delete = st.sidebar.selectbox(
        "Select document to remove",
        processed_documents
    )

    if st.sidebar.button(
        "🗑️ Delete Selected Document",
        use_container_width=True
    ):

        try:
            delete_document(
                document_to_delete
            )

            file_path = (
                DOCUMENTS_DIR / document_to_delete
            )

            if file_path.exists():
                file_path.unlink()

            refresh_documents()

            st.session_state.chat_history = []
            clear_chat_history()

            if st.session_state.processed_documents:

                db = load_vector_store()

                st.session_state.retriever = (
                    get_retriever(db)
                )

            else:
                st.session_state.retriever = None

            st.sidebar.success(
                "Document deleted successfully!"
            )

            st.rerun()

        except Exception as error:
            st.sidebar.error(
                f"Deletion failed: {error}"
            )

else:
    st.sidebar.info(
        "No processed documents yet."
    )


st.subheader(
    "💬 Ask Your Documentation"
)

if not st.session_state.processed_documents:

    st.markdown(
        """
        <div style="
            text-align: center;
            padding: 55px 20px;
            background: white;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            margin: 20px 0;
        ">
            <div style="font-size: 48px;">📚</div>
            <h2 style="color: #1e293b;">
                Welcome to DevDocs AI
            </h2>
            <p style="color: #64748b; font-size: 16px;">
                Your personal technical documentation assistant.
            </p>
            <p style="color: #64748b;">
                Upload your PDF documents to get started.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

else:

    if not st.session_state.chat_history:

        st.markdown(
            """
            <div style="
                text-align: center;
                padding: 45px 20px;
                background: white;
                border: 1px solid #e2e8f0;
                border-radius: 16px;
                margin: 20px 0;
            ">
                <div style="font-size: 42px;">🤖</div>
                <h2 style="color: #1e293b;">
                    Welcome to DevDocs AI
                </h2>
                <p style="color: #64748b;">
                    Ask anything about your uploaded technical documentation.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    if st.button("🧹 Clear Chat"):

        st.session_state.chat_history = []

        clear_chat_history()

        st.rerun()

    for message in st.session_state.chat_history:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )

            if message.get("sources"):

                with st.expander(
                    "📖 View Sources"
                ):

                    for source in message["sources"]:
                        st.write(
                            f"**{source['filename']}** "
                            f"— Page {source['page']}"
                        )

    question = st.chat_input(
        "Ask a question about your documentation..."
    )

    if question:

        previous_history = (
            st.session_state.chat_history.copy()
        )

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        save_chat_history(
            st.session_state.chat_history
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching your documentation..."
            ):

                try:

                    if st.session_state.retriever is None:

                        db = load_vector_store()

                        st.session_state.retriever = (
                            get_retriever(db)
                        )

                    result = answer_question(
                        question,
                        st.session_state.retriever,
                        previous_history
                    )

                    answer = result["answer"]

                    citations = get_source_citations(
                        result["sources"]
                    )

                    st.markdown(answer)

                    with st.expander(
                        "📖 View Sources"
                    ):

                        if citations:

                            for citation in citations:
                                st.write(
                                    f"**{citation['filename']}** "
                                    f"— Page {citation['page']}"
                                )

                        else:
                            st.write(
                                "No sources available."
                            )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": citations
                    })

                    save_chat_history(
                        st.session_state.chat_history
                    )

                except Exception as error:

                    error_message = (
                        f"An error occurred: {error}"
                    )

                    st.error(
                        error_message
                    )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_message,
                        "sources": []
                    })

                    save_chat_history(
                        st.session_state.chat_history
                    )