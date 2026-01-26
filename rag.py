from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

VECTOR_DB_PATH = "vectorstore"

def run_rag(question: str):
    # 🔐 Embeddings
    embeddings = OpenAIEmbeddings()

    # 📦 Load Vector Store
    vectorstore = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 🧠 LLM (cheap & good)
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0
    )

    # 📜 RAG Prompt
    prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Answer the question ONLY using the context below.
If the answer is not present in the context, say:
"Answer not found in the provided document."

Context:
{context}

Question:
{question}
""")

    # 🔗 LCEL Chain
    chain = (
        {
            "context": retriever,
            "question": lambda x: x
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # ▶️ Run chain
    result = chain.invoke(question)
    return result


if __name__ == "__main__":
    q = input("❓ Ask a question: ")
    answer = run_rag(q)

    print("\n🤖 Answer:\n")
    print(answer)
