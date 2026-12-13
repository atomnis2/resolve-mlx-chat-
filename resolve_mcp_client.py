import asyncio
import os
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


DEFAULT_RESOLVE_MCP_PATH = (
    "/Applications/DaVinci Resolve/DaVinci Resolve.app/"
    "Contents/Applications/ResolveMCP"
)


class DirectResolveMCP:
    def __init__(self, binary_path: str = DEFAULT_RESOLVE_MCP_PATH):
        self.binary_path = binary_path
        self.exit_stack = AsyncExitStack()
        self.session: ClientSession | None = None
        self.openai_tools: list[dict] = []

    async def connect(self) -> list[dict]:
        if not os.path.exists(self.binary_path):
            raise FileNotFoundError(
                f"ResolveMCP binary not found at: {self.binary_path}\n"
                "Ensure DaVinci Resolve Studio 21.1+ (direct Blackmagic download) is installed."
            )

        server_params = StdioServerParameters(
            command=self.binary_path,
            args=[],
            env=os.environ.copy(),
        )

        read_stream, write_stream = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        self.session = await self.exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self.session.initialize()

        tools_response = await self.session.list_tools()
        self.openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.inputSchema or {"type": "object", "properties": {}},
                },
            }
            for tool in tools_response.tools
        ]
        return self.openai_tools

    async def call_tool(self, name: str, arguments: dict) -> str:
        if not self.session:
            raise RuntimeError("Not connected to ResolveMCP.")
        result = await self.session.call_tool(name, arguments)
        parts = []
        for item in result.content:
            if hasattr(item, "text"):
                parts.append(item.text)
            else:
                parts.append(str(item))
        return "\n".join(parts) if parts else "Tool executed with empty output."

    async def close(self):
        await self.exit_stack.aclose()
        self.session = None
