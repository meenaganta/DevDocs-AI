# DevDocs AI 📚

**An AI-Powered Technical Documentation Assistant**

DevDocs AI is a web application that allows users to upload technical PDF documents and ask questions about their content. It uses AI to find relevant information and generate answers with source citations.

## Features

- Upload multiple PDF documents.
- Extract text from regular and scanned PDFs.
- OCR support using Tesseract.
- Convert document text into chunks.
- Generate embeddings using Hugging Face.
- Store embeddings in ChromaDB.
- Search documents using semantic search.
- Generate answers using the Groq API.
- Ask follow-up questions.
- View source citations with page numbers.
- Save chat history.
- Delete processed documents.
- Prevent duplicate document chunks.

## Tech Stack

- Python
- Streamlit
- LangChain
- Groq API
- Hugging Face Transformers
- PyTorch
- ChromaDB
- PyMuPDF
- Tesseract OCR

## Project Structure

    DevDocs-AI/
    │
    ├── app.py
    ├── config.py
    ├── style.css
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    │
    ├── .streamlit/
    │   └── config.toml
    │
    ├── ingestion/
    │   ├── __init__.py
    │   ├── pdf_loader.py
    │   └── text_splitter.py
    │
    ├── embeddings/
    │   ├── __init__.py
    │   └── embedding_model.py
    │
    ├── vectorstore/
    │   ├── __init__.py
    │   └── chroma_db.py
    │
    ├── rag/
    │   ├── __init__.py
    │   ├── retriever.py
    │   └── qa_chain.py
    │
    ├── utils/
    │   ├── __init__.py
    │   ├── citations.py
    │   └── chat_storage.py
    │
    ├── test_qa.py
    └── test_retrieval.py

## Installation

### 1. Clone the Repository

    git clone https://github.com/YOUR_USERNAME/DevDocs-AI.git
    cd DevDocs-AI

### 2. Create a Virtual Environment

    python -m venv venv

### 3. Activate the Environment

    venv\Scripts\Activate.ps1

### 4. Install Dependencies

    pip install -r requirements.txt

### 5. Configure Environment Variables

Create a `.env` file in the project root and add:

    GROQ_API_KEY=your_groq_api_key
    GROQ_MODEL=llama-3.3-70b-versatile

### 6. Install Tesseract OCR

Install Tesseract OCR to enable processing of scanned PDF documents.

### 7. Run the Application

    streamlit run app.py

## Testing

Run the following commands to test document retrieval and AI question answering:

    python test_retrieval.py
    python test_qa.py