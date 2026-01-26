import os
import uuid
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from agent_core import run_agent

UPLOAD_DIR = "uploads"
VECTOR_DIR = "vectorstores"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_DIR, exist_ok=True)

app = FastAPI(title="AI Knowledge Assistant")

class ChatRequest(BaseModel):
    question: str
    vector_id: str
    session_id: str

@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    pdf_path = f"{UPLOAD_DIR}/{file_id}.pdf"
    vector_path = f"{VECTOR_DIR}/{file_id}"

    with open(pdf_path, "wb") as f:
        f.write(file.file.read())

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(vector_path)

    return {
        "message": "PDF uploaded & indexed successfully",
        "vector_id": file_id
    }

@app.post("/chat")
def chat(req: ChatRequest):
    answer = run_agent(
        question=req.question,
        vector_path=f"vectorstores/{req.vector_id}",
        session_id=req.session_id
    )
    return {"answer": answer}
