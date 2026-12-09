"""Connect to several MCP servers over stdio and present their tools as one OpenAI-style toolset."""
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@dataclass
class ToolInfo:
    server: str
    name: str
    description: str
    input_schema: dict
    read_only: bool
    destructive: bool


def strip_titles(schema):
    """Drop auto-generated 'title' keywords (token cost, no information).

    Only removes 'title' where it is a JSON-Schema keyword. Inside 'properties', keys are
    PARAMETER NAMES, and a parameter may legitimately be called 'title' (e.g. a GitHub issue).
    """
    if isinstance(schema, list):
        return [strip_titles(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if key == "title":
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {param: strip_titles(sub) for param, sub in value.items()}
        else:
            out[key] = strip_titles(value)
    return out


class MCPHub:
    """Async context manager: starts every server, lists tools, routes calls to the right server."""

    def __init__(self, servers: dict[str, list[str]]):
        self.servers = servers                      # server name -> args for `python ...`
        self.tools: dict[str, ToolInfo] = {}
        self._sessions: dict[str, ClientSession] = {}
        self._stack = AsyncExitStack()

    async def __aenter__(self):
        try:
            for server_name, args in self.servers.items():
                params = StdioServerParameters(command=sys.executable, args=args)
                read, write = await self._stack.enter_async_context(stdio_client(params))
                session = await self._stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                self._sessions[server_name] = session

                for t in (await session.list_tools()).tools:
                    if t.name in self.tools:
                        raise RuntimeError(f"Tool name collision: '{t.name}' from '{server_name}' "
                                           f"and '{self.tools[t.name].server}'")
                    ann = t.annotations
                    read_only = bool(ann and ann.read_only_hint)
                    # MCP spec default: destructiveHint=true. Missing annotation => assume destructive.
                    destructive = not read_only and (ann is None or ann.destructive_hint is not False)
                    self.tools[t.name] = ToolInfo(server_name, t.name, t.description or "",
                                                  strip_titles(t.input_schema), read_only, destructive)
        except BaseException:
            await self._stack.aclose()   # __aexit__ is NOT called if __aenter__ fails; clean up here
            raise
        return self

    async def __aexit__(self, *exc):
        await self._stack.aclose()       # closes sessions, then terminates server processes, in reverse order

    def openai_tools(self) -> list[dict]:
        return [{
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.input_schema},
        } for t in self.tools.values()]

    async def call(self, name: str, arguments: dict) -> tuple[str, bool]:
        tool = self.tools[name]
        result = await self._sessions[tool.server].call_tool(name, arguments)
        text = "\n".join(block.text for block in result.content if getattr(block, "type", None) == "text")
        return (text or "(tool returned no text output)"), bool(result.is_error)