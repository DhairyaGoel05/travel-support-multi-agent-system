"""Client side of the booking MCP server, used by the LangGraph approval nodes.

The server runs as a stdio subprocess (app/services/booking_mcp_server.py) and its
tools are loaded through langchain-mcp-adapters, so agents call the booking backend
over the Model Context Protocol rather than importing it directly.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import ROOT


class BookingToolError(RuntimeError):
    """The booking server refused or failed the request (bad reference, wrong state...)."""


def _client() -> MultiServerMCPClient:
    return MultiServerMCPClient({
        "booking": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "app.services.booking_mcp_server"],
            "cwd": str(ROOT),
            "env": {**os.environ},
        }
    })


def _parse(raw) -> dict | list:
    blocks = raw if isinstance(raw, list) else [raw]
    text = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in blocks).strip()
    if text.startswith("Error executing tool"):
        raise BookingToolError(text.split(":", 1)[-1].strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise BookingToolError(text or "Empty response from booking service.") from None


async def acall(tool: str, **args) -> dict | list:
    tools = {t.name: t for t in await _client().get_tools()}
    if tool not in tools:
        raise BookingToolError(f"Booking service has no tool named {tool}.")
    return _parse(await tools[tool].ainvoke(args))


def call(tool: str, **args) -> dict | list:
    """Synchronous wrapper. The graph runs in a worker thread with no event loop."""
    return asyncio.run(acall(tool, **args))
