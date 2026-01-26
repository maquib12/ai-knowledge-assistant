from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import ToolMessage, HumanMessage, AIMessage

from tools import calculator, current_date

load_dotenv()

VECTOR_DB_PATH = "vectorstore"

# 🔐 Simple in-memory chat history (CUSTOM MEMORY)
CHAT_HISTORY = []

TOOLS = {
    "calculator": calculator,
    "current_date": current_date,
}

def run_agent(question: str):
    # Load vector store
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # LLM with tools
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0
    ).bind_tools(list(TOOLS.values()))

    # Prompt
    prompt = ChatPromptTemplate.from_template("""
You are an intelligent AI assistant.

Previous conversation:
{history}

Rules:
- Use document context if relevant
- Remember previous answers
- Use tools when required
- Do not hallucinate

Context:
{context}

User Question:
{question}
""")

    # Retrieve document context
    docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in docs])

    # Format history as text
    history_text = ""
    for msg in CHAT_HISTORY:
        if isinstance(msg, HumanMessage):
            history_text += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history_text += f"AI: {msg.content}\n"

    # First LLM call
    messages = prompt.format_messages(
        history=history_text,
        context=context,
        question=question
    )

    response = llm.invoke(messages)

    # 🔁 TOOL LOOP
    while response.tool_calls:
        tool_messages = []

        for tool_call in response.tool_calls:
            tool = TOOLS[tool_call["name"]]
            result = tool.invoke(tool_call["args"])

            tool_messages.append(
                ToolMessage(
                    tool_call_id=tool_call["id"],
                    content=result
                )
            )

        messages = messages + [response] + tool_messages
        response = llm.invoke(messages)

    # Save to memory
    CHAT_HISTORY.append(HumanMessage(content=question))
    CHAT_HISTORY.append(AIMessage(content=response.content))

    return response.content


if __name__ == "__main__":
    while True:
        q = input("\n❓ Ask anything (type 'exit' to quit): ")
        if q.lower() == "exit":
            break
        print("\n🤖 Answer:\n")
        print(run_agent(q))
