# ============================================
# MY AI PDF CHATBOT - FINAL WORKING VERSION
# Using HuggingFace Embeddings (No API needed!)
# ============================================

# Import all tools
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load API key
load_dotenv()
load_dotenv("apikey.env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Check if API key is provided
if not GROQ_API_KEY:
    st.sidebar.warning("🔑 GROQ_API_KEY not found in environment.")
    GROQ_API_KEY = st.sidebar.text_input("Enter Groq API Key:", type="password")
    if not GROQ_API_KEY:
        st.info("👈 Please enter your Groq API Key in the sidebar or configure it in `apikey.env` to start.")
        st.stop()

# Page styling and header
st.set_page_config(page_title="My AI PDF Chatbot", page_icon="📚", layout="centered")

# Custom Title and Subtitle with a nice visual header
st.markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h1 style="color: #4A90E2; font-family: 'Inter', sans-serif;">📚 My AI PDF Chatbot</h1>
        <p style="font-size: 1.1em; color: #555;">Upload any PDF and ask questions to get context-aware answers instantly!</p>
    </div>
""", unsafe_allow_html=True)

# Make upload button
uploaded_file = st.file_uploader(
    "👇 Upload your PDF here",
    type="pdf"
)

# Initialize session state for vector database and file key
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "file_key" not in st.session_state:
    st.session_state.file_key = None

# This runs when PDF is uploaded
if uploaded_file is not None:
    # Use filename and size as a key to detect if the PDF changed
    file_key = f"{uploaded_file.name}_{uploaded_file.size}"

    # If it is a new file or has not been processed yet, run processing
    if st.session_state.file_key != file_key:
        with st.status("⏳ Processing your PDF, please wait...", expanded=True) as status:
            status.write("Saving PDF file...")
            # Save PDF temporarily
            with open("temp.pdf", "wb") as f:
                f.write(uploaded_file.read())

            status.write("Reading PDF content...")
            # Read the PDF
            loader = PyPDFLoader("temp.pdf")
            documents = loader.load()

            status.write("Splitting document into manageable chunks...")
            # Cut PDF into small pieces
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = splitter.split_documents(documents)

            status.write("Loading HuggingFace Embeddings model (free, running locally)...")
            # Use HuggingFace Embeddings
            embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2"
            )

            status.write("Storing embeddings into local FAISS vector database...")
            # Store in FAISS database
            vectorstore = FAISS.from_documents(
                chunks, embeddings
            )
            
            # Cache the database and the file key
            st.session_state.vectorstore = vectorstore
            st.session_state.file_key = file_key
            status.update(label="✅ PDF loaded and indexed successfully!", state="complete", expanded=False)

    # If database is ready, build retrieval chain and take questions
    if st.session_state.vectorstore is not None:
        st.success("🎉 PDF is ready! Ask your question below.")

        # Make retriever (retrieve top 3 relevant chunks)
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})

        # Connect LLM via Groq API
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.3,
            api_key=GROQ_API_KEY
        )

        # Create prompt template
        prompt = ChatPromptTemplate.from_template("""
        Answer the question based on the context below.
        If you don't know the answer or the context doesn't mention it, say "I don't know".

        Context: {context}
        Question: {question}
        """)

        # Create chain
        def format_docs(docs):
            return "\n\n".join(
                doc.page_content for doc in docs
            )

        chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        # Question input box
        question = st.text_input(
            "💬 Type your question here:"
        )

        # Show answer
        if question:
            with st.spinner("🤖 Thinking..."):
                try:
                    answer = chain.invoke(question)
                    st.markdown("### 🤖 Answer:")
                    st.write(answer)
                except Exception as e:
                    st.error(f"Failed to get answer: {e}")