from dotenv import load_dotenv
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load env
load_dotenv()

DATA_PATH = "data/sample.pdf"
VECTOR_DB_PATH = "vectorstore"

def ingest_documents():
    print("📄 Loading PDF...")
    loader = PyPDFLoader(DATA_PATH)
    documents = loader.load()

    print(f"✅ Loaded {len(documents)} pages")

    print("✂️ Splitting text...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)

    print(f"✅ Created {len(chunks)} chunks")

    print("🔐 Creating embeddings...")
    embeddings = OpenAIEmbeddings()

    print("📦 Saving to FAISS vector store...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTOR_DB_PATH)

    print("🎉 Ingestion successful!")

if __name__ == "__main__":
    ingest_documents()
