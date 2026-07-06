from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient


tavily = TavilyClient()


@tool
def search(query: str) -> str:
    """
    Tool that searches over internet.
    Args: 
        query: The query to search for.
    Returns:
        The search result.
    """
    print(f"Searching for: {query}")
    return tavily.search(query=query)

# from langchain_tavily import TavilySearch

llm = ChatOpenAI(model="gpt-5-nano", temperature=0)
# tools = [TavilySearch()]
tools = [search]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from langchain-course-DSK!")
    result = agent.invoke({
        "messages": [
            HumanMessage(content="Search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details.")],
    })
    print(result)

if __name__ == "__main__":
    main()
