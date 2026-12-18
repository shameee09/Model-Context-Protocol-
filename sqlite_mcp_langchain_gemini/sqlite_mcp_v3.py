
import asyncio
import os
import traceback
from pathlib import Path

from dotenv import load_dotenv

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from langchain_mcp_adapters.tools import load_mcp_tools
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

ENV_PATH = BASE_DIR / ".env"
DB_PATH = BASE_DIR / "database.db"

UVX_PATH = Path(r"C:\Users\admin\.local\bin\uvx.exe")

PYTHON_PATH = r"D:\Users\admin\anaconda3\python.exe"


# ==================================================
# 2. LOAD ENVIRONMENT VARIABLES
# ==================================================

load_dotenv(dotenv_path=ENV_PATH, override=True)

print("\nEnvironment variables loaded from .env file")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY not found. Please check your .env file."
    )


# ==================================================
# 3. INITIALIZE GEMINI MODEL
# ==================================================

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    google_api_key=GOOGLE_API_KEY
)

print("Gemini model initialized successfully!")


# ==================================================
# 4. CONFIGURE SQLITE MCP SERVER
# ==================================================

if not UVX_PATH.exists():
    raise FileNotFoundError(
        f"uvx.exe not found: {UVX_PATH}"
    )

if not Path(PYTHON_PATH).exists():
    raise FileNotFoundError(
        f"Python interpreter not found: {PYTHON_PATH}"
    )

if not DB_PATH.exists():
    raise FileNotFoundError(
        f"Database file not found: {DB_PATH}"
    )

server_params = StdioServerParameters(
    command=str(UVX_PATH),
    args=[
        "--python",
        PYTHON_PATH,
        "--with",
        "mcp==1.30.0",
        "--with",
        "pydantic==2.11.7",
        "mcp-server-sqlite",
        "--db-path",
        str(DB_PATH),
    ],
)

print("SQLite MCP server configured!")


# ==================================================
# 5. PROCESS USER QUERY
# ==================================================

async def process_query(agent, query):

    print("\nSending query to Gemini agent...")

    response = await agent.ainvoke({
        "messages": [
            {
                "role": "user",
                "content": query
            }
        ]
    })

    print("Agent response received!")

    content = response["messages"][-1].content

    # Convert MCP text blocks into readable output
    if isinstance(content, list):

        formatted_content = []

        for item in content:

            if isinstance(item, dict):

                if item.get("type") == "text":
                    formatted_content.append(item.get("text", ""))

            elif isinstance(item, str):
                formatted_content.append(item)

        return "\n".join(formatted_content)

    return content


# ==================================================
# 6. MAIN APPLICATION
# ==================================================

async def main():

    print("\nConnecting to SQLite MCP server...\n")

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            # Initialize MCP session
            await session.initialize()

            print("Connected to SQLite MCP server!")

            # Load MCP tools
            tools = await load_mcp_tools(session)

            print("\nAvailable MCP tools:")

            for tool in tools:
                print(f"- {tool.name}")

            # Create LangChain agent
            agent = create_agent(model, tools)

            print("\n" + "=" * 55)
            print("       SQLite Database Assistant")
            print("=" * 55)
            print("Ask questions about your SQLite database.")
            print("Type 'exit' to quit.")
            print("=" * 55)

            # Interactive query loop
            while True:

                query = input("\nEnter your query: ").strip()

                if query.lower() == "exit":

                    print("\nThank you for using SQLite Database Assistant!")
                    break

                if not query:
                    continue

                try:

                    print("\nProcessing your query...\n")

                    answer = await process_query(agent, query)

                    print("\nAnswer:")
                    print("-" * 55)
                    print(answer)
                    print("-" * 55)

                except Exception as e:

                    print("\nQuery processing error:")
                    print(f"{type(e).__name__}: {e}")

                    traceback.print_exception(e)


# ==================================================
# 7. APPLICATION ENTRY POINT
# ==================================================

if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("\nApplication stopped by user.")

    except Exception as e:

        print("\nApplication error:")
        traceback.print_exception(e)
