# 📚 AI PDF Chatbot

An intelligent, context-aware PDF Chatbot built with **Streamlit**, **LangChain**, and **FAISS**. This application allows users to upload any PDF document and ask questions about its content. The bot uses local HuggingFace embeddings for vector storage (completely free) and connects to Llama-3.3 on Groq for lightning-fast, high-accuracy answers.

---

## 🌟 Features
* **Free local embeddings**: Uses HuggingFace `all-MiniLM-L6-v2` locally to embed text chunks, meaning zero API cost for embedding generation.
* **Lightning-fast answers**: Integrates the Groq API running `llama-3.3-70b-versatile` for near-instant responses.
* **Session State Caching (Optimized)**: The uploaded PDF is only parsed, split, and embedded **once** when first uploaded. Subsequent questions retrieve answers instantly without re-processing the document.
* **Visual Status Trackers**: Displays step-by-step processing states (parsing, embedding, database indexing) using Streamlit's modern status expanders.

---

## ⚙️ Architecture & Workflow

Here is how the application processes a document and answers questions:

```mermaid
graph TD
    A[Upload PDF] --> B[PyPDFLoader Reads Document]
    B --> C[RecursiveTextSplitter Creates Chunks]
    C --> D[HuggingFace Embeddings Model Embeds Text]
    D --> E[FAISS Vector Store Stores Chunks & Embeddings]
    E --> F[Database Cached in Streamlit Session State]
    F --> G[User Submits Question]
    G --> H[FAISS Retriever Pulls Top 3 Matching Chunks]
    H --> I[Groq LLM Llama-3.3 Synthesizes Contextual Answer]
    I --> J[User Sees Answer on Web Interface]
```

1. **Upload & Parse**: The user uploads a PDF. The application reads the document page-by-page using `PyPDFLoader`.
2. **Text Chunking**: The extracted text is divided into blocks of 1000 characters (with 200-character overlaps) to preserve sentence contexts.
3. **Vector Generation**: Text chunks are converted into dense vector embeddings using the `all-MiniLM-L6-v2` model locally.
4. **Vector Database (FAISS)**: The embeddings are indexed into a local FAISS vector store.
5. **Caching**: The FAISS database index is saved in the Streamlit page's `st.session_state` so that it doesn't get rebuilt on every page interaction.
6. **Query & Retrieval**: When the user enters a question, the application queries FAISS to retrieve the top 3 most relevant context blocks, feeds them to the LLM (Groq), and outputs the generated answer.

---

## 🛠️ Tech Stack & Rationale

| Technology | Role | Rationale |
| :--- | :--- | :--- |
| **Streamlit** | Frontend UI Framework | Allows building interactive, styled web interfaces in pure Python with minimal development time. |
| **LangChain** | LLM Orchestration Framework | Provides structured connectors, prompt templates, and execution runnables (`LCEL`) to easily stitch retrievers, prompts, and LLMs together. |
| **HuggingFace Embeddings** | Sentence Embeddings | `all-MiniLM-L6-v2` runs locally, is fast, highly accurate, and costs nothing to run. |
| **FAISS** | Vector Database | Runs in-memory, requires no remote database setup, and performs ultra-fast nearest-neighbor searches. |
| **Groq API (Llama 3.3)** | Large Language Model | Offers extremely high token-per-second generation speeds and excellent logical reasoning capabilities. |

---

## 🚀 Setup & Installation

### Prerequisites
Make sure you have **Python 3.8+** installed on your system.

### 1. Install Dependencies
Open your terminal in the project directory and run:
```bash
python -m pip install -r requirements.txt
```
*(If `python` is not in your PATH, try `py -m pip install -r requirements.txt`)*

### 2. Configure Your API Key
Create a file named `apikey.env` in the root directory (this is already ignored by Git to keep your key secure) and add your Groq API key:
```env
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
```
*(You can obtain a free Groq API key from the [Groq Console](https://console.groq.com/))*

### 3. Run the App
Start the Streamlit development server:
```bash
python -m streamlit run app.py
```
Open the local URL (usually `http://localhost:8501`) in your browser to interact with the application!
