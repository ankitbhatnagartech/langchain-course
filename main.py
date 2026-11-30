from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

load_dotenv()


llm = ChatGroq(temperature=0, model="openai/gpt-oss-20b")

tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(content="What does the search tool return for Karnataka?")
            ]
        }
    )
    print(result)


if __name__ == "__main__":
    main()
