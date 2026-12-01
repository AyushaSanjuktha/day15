import os
import hmac
import json
import uvicorn

from typing import Annotated
from dotenv import load_dotenv
from pydantic import Field
from starlette.responses import JSONResponse
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ai_project_skeleton.policy_rag import retrieve

load_dotenv()

# Mock ticket database
tickets = {
    "T-101": {"status": "open", "note": "VPN not connecting"},
    "T-102": {"status": "closed", "note": "Software installation completed"},
    "T-666": {"status": "open", "note": "Security issue"}
}

mcp = FastMCP(
    "Helpdesk MCP Server",
    host="127.0.0.1",
    port=8000
)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True)
)
def search_kb(
    question: Annotated[str, Field(min_length=3, max_length=300)]
) -> str:
    """Search the HR and IT policy knowledge base."""

    results = retrieve(question)

    if not results:
        return "No relevant policy information found."

    output = []

    for item in results:
        output.append(
            f"Source: {item['metadata']['source']}\n"
            f"Chunk: {item['chunk_id']}\n"
            f"Score: {item['score']:.4f}\n"
            f"Content: {item['text']}"
        )

    return "\n\n".join(output)


@mcp.tool(
    annotations=ToolAnnotations(readOnlyHint=True)
)
def get_ticket(
    ticket_id: Annotated[
        str, Field(pattern=r"^T-\d{3}$")
    ]
) -> str:
    """Check the status of a helpdesk ticket."""

    ticket = tickets.get(ticket_id)

    if not ticket:
        return "Ticket not found."

    return json.dumps(ticket)


@mcp.tool(
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False
    )
)
def create_ticket(
    title: Annotated[str, Field(min_length=5, max_length=100)],
    description: Annotated[
        str, Field(min_length=5, max_length=500)
    ]
) -> str:
    """Create a new helpdesk ticket."""

    ticket_id = f"T-{100 + len(tickets) + 1}"

    tickets[ticket_id] = {
        "status": "open",
        "note": description
    }

    return f"Ticket created successfully. ID: {ticket_id}"


# Bearer token authentication
class BearerAuthMiddleware:

    def __init__(self, app):
        self.app = app
        self.token = os.getenv("MCP_AUTH_TOKEN")

    async def __call__(self, scope, receive, send):

        if scope["type"] == "http":

            headers = dict(scope.get("headers", []))
            auth = headers.get(b"authorization", b"").decode()

            expected = "Bearer " + (self.token or "")

            if not self.token or not hmac.compare_digest(
                auth, expected
            ):
                response = JSONResponse(
                    {"error": "Unauthorized"},
                    status_code=401
                )
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


if __name__ == "__main__":

    app = BearerAuthMiddleware(mcp.streamable_http_app())

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
