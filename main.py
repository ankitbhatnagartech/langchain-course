from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

load_dotenv()

class Source(BaseModel):
    """Schema for a source used by the agent."""
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for the agent's response with answer and sources"""
    answer: str = Field(description="The answer provided by the agent")
    sources: list[Source] = Field(default_factory=list,description="A list of sources used to generate the answer")


llm = ChatGroq(temperature=0, model="openai/gpt-oss-20b")

tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)
structured_llm = llm.with_structured_output(
    AgentResponse,
    method="json_schema",
)


def main():
    print("Hello from langchain-course!")
    question = "Search for Karnataka with the search tool and summarize the results."
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(content=question)
            ]
        }
    )
    search_results = [
        message.content
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]
    if not search_results:
        raise RuntimeError("The agent did not return any search-tool results.")

    answer = structured_llm.invoke(
        [
            SystemMessage(
                content=(
                    "Format the search results as the requested response. "
                    "Use only the supplied results and do not invent URLs."
                )
            ),
            HumanMessage(
                content=(
                    f"Question: {question}\n\n"
                    f"Search results: {search_results}\n\n"
                    f"Draft answer: {result['messages'][-1].content}"
                )
            ),
        ]
    )
    print(answer.model_dump())


if __name__ == "__main__":
    main()
