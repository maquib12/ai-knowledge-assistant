from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import ToolMessage

from tools import calculator, current_date

load_dotenv()

VECTOR_DB_PATH = "vectorstore"

TOOLS = {
    "calculator": calculator,
    "current_date": current_date,
}

def run_agent(question: str):
    # 🔐 Load vector DB
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 🧠 LLM with tools
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0
    ).bind_tools(list(TOOLS.values()))

    # 📜 Prompt
    prompt = ChatPromptTemplate.from_template("""
You are an intelligent AI assistant.

Rules:
- Use document context if relevant
- Call tools if calculation or date is required
- Do NOT hallucinate
- If info not found, say so clearly

Context:
{context}

Question:
{question}
""")

    # 🔍 Retrieve context
    docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in docs])

    # 🧠 First LLM call
    messages = prompt.format_messages(
        context=context,
        question=question
    )

    response = llm.invoke(messages)

    # 🔁 TOOL CALL LOOP
    while response.tool_calls:
        tool_messages = []

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            tool = TOOLS[tool_name]
            tool_result = tool.invoke(tool_args)

            tool_messages.append(
                ToolMessage(
                    tool_call_id=tool_call["id"],
                    content=tool_result
                )
            )

        messages = messages + [response] + tool_messages
        response = llm.invoke(messages)

    return response.content


if __name__ == "__main__":
    q = input("❓ Ask anything: ")
    print("\n🤖 Final Answer:\n")
    print(run_agent(q))
