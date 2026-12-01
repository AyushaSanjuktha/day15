import asyncio
import os
import json

from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from memory import Memory

load_dotenv()

SERVER_URL = "http://127.0.0.1:8000/mcp"
TOKEN = os.getenv("MCP_AUTH_TOKEN")

memory = Memory(max_turns=4)


async def main():

    if not TOKEN:
        print("MCP token not found!")
        return

    headers = {
        "Authorization": f"Bearer {TOKEN}"
    }

    async with streamablehttp_client(
        SERVER_URL,
        headers=headers
    ) as (read_stream, write_stream, _):

        async with ClientSession(
            read_stream,
            write_stream
        ) as session:

            await session.initialize()

            print("\nConnected to Helpdesk MCP Server!")

            tools = await session.list_tools()

            print("\nAvailable Tools:")

            for tool in tools.tools:
                print("-", tool.name)

            tool_name = input("\nEnter tool name: ")

            selected_tool = next(
                (tool for tool in tools.tools
                 if tool.name == tool_name),
                None
            )

            if not selected_tool:
                print("Tool not found!")
                return

            print("\nEnter arguments as JSON:")
            arguments = json.loads(input())

            question = (
                f"Tool: {tool_name}\n"
                f"Arguments: {json.dumps(arguments)}"
            )

            print("\n========== MEMORY CONTEXT ==========")

            context = memory.get_context(question)
            print(context)

            read_only = (
                selected_tool.annotations is not None
                and selected_tool.annotations.readOnlyHint is True
            )

            if not read_only:

                approval = input(
                    "This tool may modify data. Approve? (yes/no): "
                )

                if approval.lower() != "yes":
                    print("Tool execution cancelled.")
                    return

            result = await session.call_tool(
                tool_name,
                arguments
            )

            print("\nTool Result:")

            answer = ""

            for item in result.content:
                if hasattr(item, "text"):
                    print(item.text)
                    answer += item.text + "\n"

            memory.add_turn(question, answer)

            print("\nConversation saved to memory!")


if __name__ == "__main__":
    asyncio.run(main())