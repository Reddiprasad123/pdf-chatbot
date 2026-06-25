# PDF Chatbot
A RAG-based PDF chatbot that answers questions from uploaded documents using AI.

## Features
1. Upload any PDF document
2. Ask questions in natural language
3. Get accurate answers with source page references
4. Chat history saved to CSV

## Tech Stack
1. Python
2. LangChain
3. FAISS
4. HuggingFace Embeddings
5. Groq LLM (llama-3.3-70b)
6. Streamlit

## How to Run
1. Clone the repository
2. Install dependencies: pip install -r requirements.txt
3. Add your GROQ_API_KEY to .env file
4. Run: streamlit run app.py
