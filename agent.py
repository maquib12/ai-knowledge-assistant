from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from langchain.agents import create_react_agent
from langchain.agents.agent_executor import AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from tools import calculator, current_date

load_dotenv()

VECTOR_DB_PATH = "vectorstore"

def run_agent(question: str):
    # Load vector store
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # LLM
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0
    )

    # Tools
    tools = [calculator, current_date]

    # ReAct Prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an intelligent AI assistant.

You can use tools when necessary.
Use document context if relevant.
If unsure, say you don't know.
"""
        ),
        ("human", "{input}"),
        ("assistant", "{agent_scratchpad}")
    ])

    # Create ReAct Agent
    agent = create_react_agent(
        llm=llm,
        tools=tools,
        prompt=prompt
    )

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True
    )

    # Retrieve document context
    docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in docs])

    final_input = f"""
Document context (use only if relevant):
{context}

Question:
{question}
"""

    result = agent_executor.invoke({"input": final_input})
    return result["output"]


if __name__ == "__main__":
    q = input("❓ Ask anything: ")
    print("\n🤖 Final Answer:\n")
    print(run_agent(q))
