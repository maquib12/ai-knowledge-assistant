# AI Knowledge Assistant

Upload a PDF and ask questions about it. The assistant answers from the document's content using Retrieval-Augmented Generation (RAG), remembers the conversation for each user session, and can call tools when a question needs them.

## Features
- PDF upload with chunking, OpenAI embeddings and a separate FAISS index per document
- RAG question answering with LangChain, grounded in the uploaded document
- Agent with tool calling (calculator, current date) and a tool-execution loop
- Session-based memory, so each user keeps their own conversation history
- FastAPI backend with `/upload` and `/chat` endpoints
- Streamlit frontend for uploading and chatting

## Architecture
1. `POST /upload` saves the PDF, splits it into 1,000-character chunks (200 overlap), embeds them and stores a FAISS index under a unique `vector_id`.
2. `POST /chat` takes `question`, `vector_id` and `session_id`, retrieves the top 3 chunks, adds the session's history and lets the LLM call tools before answering.

## Tech stack
Python, FastAPI, LangChain, OpenAI API, FAISS, Streamlit

## Run locally
```bash
git clone https://github.com/maquib12/ai-knowledge-assistant.git
cd ai-knowledge-assistant
pip install -r requirements.txt streamlit
echo "OPENAI_API_KEY=your_key_here" > .env
uvicorn app:app --reload
streamlit run frontend.py