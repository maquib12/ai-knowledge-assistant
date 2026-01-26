from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

VECTOR_DB_PATH = "vectorstore"

def get_relevant_docs(query: str):
    embeddings = OpenAIEmbeddings()

    vectorstore = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # ✅ NEW WAY (LCEL)
    docs = retriever.invoke(query)
    return docs


if __name__ == "__main__":
    query = input("❓ Enter your question: ")
    docs = get_relevant_docs(query)

    print("\n📄 Relevant Chunks:\n")
    for i, doc in enumerate(docs, 1):
        print(f"--- Chunk {i} ---")
        print(doc.page_content)
        print()
