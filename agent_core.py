from dotenv import load_dotenv
from typing import Dict, List

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import (
    ToolMessage,
    HumanMessage,
    AIMessage,
    BaseMessage,
)

from tools import calculator, current_date

load_dotenv()

# 🔐 Session-wise memory store
SESSION_MEMORY: Dict[str, List[BaseMessage]] = {}

TOOLS = {
    "calculator": calculator,
    "current_date": current_date,
}

def run_agent(
    question: str,
    vector_path: str,
    session_id: str
) -> str:
    # Init memory for new session
    if session_id not in SESSION_MEMORY:
        SESSION_MEMORY[session_id] = []

    chat_history = SESSION_MEMORY[session_id]

    # Load vector DB
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(
        vector_path,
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
- Remember conversation for this session
- Use tools when required
- Do not hallucinate

Context:
{context}

User Question:
{question}
""")

    # Retrieve context
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)

    # Format history
    history_text = ""
    for msg in chat_history:
        if isinstance(msg, HumanMessage):
            history_text += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history_text += f"AI: {msg.content}\n"

    messages = prompt.format_messages(
        history=history_text,
        context=context,
        question=question
    )

    response = llm.invoke(messages)

    # 🔁 Tool loop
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

    # Save session memory
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=response.content))

    return response.content
