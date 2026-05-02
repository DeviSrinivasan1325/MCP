import asyncio
import os
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

load_dotenv('C:/AI Course/MCP/mcp-sqlite-langchain-gemini/sqlite_mcp_langchain_groq/.env')
print("Environment variables loaded from .env file")

model = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0,
)

server_params = StdioServerParameters(
    command="uv",
    args=[
        "--directory",
        "C:/AI Course/MCP/servers/servers-archived/src/sqlite",
        "run",
        "mcp-server-sqlite",
        "--db-path",
        "C:/AI Course/MCP/mcp-sqlite-langchain-gemini/sqlite_mcp_langchain_groq/database.db",
    ],
)

async def main():
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await load_mcp_tools(session)
            print(f"Loaded {len(tools)} tools: {[t.name for t in tools]}")

            # langgraph's create_react_agent handles MCP tools natively
            agent = create_react_agent(model, tools)

            print("\nSQLite Database Assistant (type 'exit' to quit)")

            while True:
                query = input("\nEnter your query: ").strip()
                if query.lower() == 'exit':
                    break
                if not query:
                    continue

                print("\nProcessing...\n")
                try:
                    result = await agent.ainvoke(
                        {"messages": [{"role": "user", "content": query}]}
                    )
                    print(f"\nAnswer: {result['messages'][-1].content}")
                except Exception as e:
                    print(f"\nError: {e}")

if __name__ == "__main__":
    asyncio.run(main())