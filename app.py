# Import required libraries
from dotenv import load_dotenv
import os
import streamlit as st
from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import tempfile
import csv
from datetime import datetime

# Load environment variables from .env file
load_dotenv()

# Connect to Groq API using the key from .env file
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Function to save chat history to CSV file
def save_to_csv(pdf_name, question, answer, source_pages):
    try:
        # Check if CSV file already exists
        file_exists = os.path.exists("chat_history.csv")
        
        # Open CSV file in append mode
        with open("chat_history.csv", "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            
            # Write header only if file is new
            if not file_exists:
                writer.writerow(["id", "pdf_name", "question", "answer", "source_pages", "created_at"])
            
            # Write the question and answer as a new row
            writer.writerow([
                datetime.now().strftime("%Y%m%d%H%M%S"),
                pdf_name,
                question,
                answer,
                str(source_pages),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ])
        print("✅ Saved to CSV!")
    except Exception as e:
        print(f"❌ CSV Error: {e}")

# Set up the Streamlit web page configuration
st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

# Initialize session state variables to store data between interactions
if "messages" not in st.session_state:
    st.session_state.messages = []  # Stores chat history

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None  # Stores FAISS vector database

if "pdf_info" not in st.session_state:
    st.session_state.pdf_info = None  # Stores PDF file information

# ── Left Sidebar ──
with st.sidebar:
    st.markdown("### 📄 PDF Chatbot")
    st.markdown("Ask questions about any PDF document")
    st.divider()

    # PDF file upload widget
    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type="pdf",
        help="Maximum 200MB"
    )

    # Process PDF when user clicks the button
    if uploaded_file is not None:
        if st.button("Process PDF", use_container_width=True, type="primary"):
            with st.spinner("Processing your PDF..."):

                # Save uploaded PDF to a temporary file on disk
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                # Load PDF and extract text from all pages
                loader = PyPDFLoader(tmp_path)
                documents = loader.load()

                # Split the PDF text into smaller chunks for better search
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1500,   # Each chunk has 1500 characters
                    chunk_overlap=150  # Chunks overlap by 150 characters
                )
                chunks = splitter.split_documents(documents)

                # Convert text chunks into numerical embeddings using HuggingFace
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

                # Store embeddings in FAISS vector database for fast search
                st.session_state.vectorstore = FAISS.from_documents(
                    chunks, embeddings
                )

                # Save PDF information to session state
                st.session_state.pdf_info = {
                    "name": uploaded_file.name,
                    "pages": len(documents),
                    "chunks": len(chunks)
                }

                # Clear previous chat messages when new PDF is uploaded
                st.session_state.messages = []
                st.success("PDF processed successfully!")

    # Show PDF details in sidebar after processing
    if st.session_state.pdf_info:
        st.divider()
        info = st.session_state.pdf_info
        st.markdown(f"""
        **📋 {info['name']}**
        - Pages: {info['pages']}
        - Chunks: {info['chunks']}
        - Status: ✅ Ready
        """)

    st.divider()

    # Set the AI model to use for answering questions
    model = "llama-3.3-70b-versatile"

    # Show clear chat button only if there are messages
    if st.session_state.messages:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# ── Main Chat Area ──

# Show PDF name and details if PDF is processed
if st.session_state.pdf_info:
    info = st.session_state.pdf_info
    st.markdown(f"### 💬 {info['name']}")
    st.caption(f"{info['pages']} pages · {info['chunks']} chunks · Ready to chat")
    st.divider()
else:
    # Show welcome message if no PDF is uploaded yet
    st.markdown("""
    <div style='text-align:center; padding:60px 20px;'>
        <h2>📄 PDF Chatbot</h2>
        <p>Upload a PDF from the sidebar to get started</p>
        <p style='font-size:13px'>You can ask any question about your document</p>
    </div>
    """, unsafe_allow_html=True)

# Display all previous chat messages on screen
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show source pages for assistant messages
        if message["role"] == "assistant" and "sources" in message:
            if message["sources"]:
                source_text = " ".join([f"📄 Page {p}" for p in message["sources"]])
                st.caption(f"Sources: {source_text}")

# Chat input box at the bottom of the page
if question := st.chat_input("Ask a question about your PDF..."):

    # Check if PDF is uploaded before answering
    if st.session_state.vectorstore is None:
        st.error("Please upload and process a PDF first!")
    else:
        # Add user question to chat history
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        # Show user question in chat
        with st.chat_message("user"):
            st.markdown(question)

        # Generate and show AI answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):

                # Search FAISS vector database for relevant chunks
                docs = st.session_state.vectorstore.similarity_search(
                    question, k=5
                )

                # Combine relevant chunks into one context string
                context = "\n".join([doc.page_content for doc in docs])

                # Get page numbers of retrieved chunks
                source_pages = list(set([
                    doc.metadata.get("page", 0) + 1
                    for doc in docs
                ]))
                source_pages.sort()

                # Send question and context to Groq LLM for answer
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            # System prompt tells AI how to behave
                            "role": "system",
                            "content": "You are a helpful assistant. Answer questions based only on the provided context. Be clear and detailed."
                        },
                        {
                            # User prompt includes context from PDF and the question
                            "role": "user",
                            "content": f"""Context:
{context}

Question: {question}

Answer based only on the context above:"""
                        }
                    ]
                )

                # Extract answer from Groq response
                answer = response.choices[0].message.content

                # Display the answer on screen
                st.markdown(answer)

                # Show which pages the answer came from
                if source_pages:
                    source_text = " ".join([f"📄 Page {p}" for p in source_pages])
                    st.caption(f"Sources: {source_text}")

                # Save question and answer to CSV file
                save_to_csv(
                    st.session_state.pdf_info["name"],
                    question,
                    answer,
                    source_pages
                )

                # Add assistant answer to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": source_pages
                })