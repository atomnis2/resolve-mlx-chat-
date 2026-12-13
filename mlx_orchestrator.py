import json
from typing import Callable, Awaitable
from openai import AsyncOpenAI
from resolve_mcp_client import DirectResolveMCP


SYSTEM_PROMPT = """You are a DaVinci Resolve Studio editing assistant connected directly to ResolveMCP.
Rules for small local models:
1. Always inspect the current project or timeline first before making edits.
2. Keep any generated Resolve Python or Lua scripts concise, defensive, and verified (check that GetCurrentProject() and GetCurrentTimeline() are not None).
3. Explain briefly what you are about to do before calling a tool.
"""


class MLXResolveAgent:
    def __init__(
        self,
        mcp_client: DirectResolveMCP,
        base_url: str = "http://localhost:1234/v1",
        model_name: str = "local-model",
    ):
        self.mcp = mcp_client
        self.model_name = model_name
        self.client = AsyncOpenAI(base_url=base_url, api_key="mlx-local")
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def update_endpoint(self, base_url: str, model_name: str):
        self.client = AsyncOpenAI(base_url=base_url, api_key="mlx-local")
        self.model_name = model_name

    async def run_turn(
        self,
        user_text: str,
        approve_callback: Callable[[str, dict], Awaitable[bool]],
        status_callback: Callable[[str], None],
    ) -> str:
        self.messages.append({"role": "user", "content": user_text})

        # Keep context compact for 16GB unified memory
        if len(self.messages) > 16:
            self.messages = [self.messages[0]] + self.messages[-14:]

        while True:
            status_callback("Thinking with local MLX...")
            response = await self.client.chat.completions.create(
                model=self.model_name,
                messages=self.messages,
                tools=self.mcp.openai_tools if self.mcp.openai_tools else None,
                temperature=0.2,
            )

            msg = response.choices[0].message
            assistant_dict = {"role": "assistant", "content": msg.content or ""}

            if msg.tool_calls:
                assistant_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            self.messages.append(assistant_dict)

            if not msg.tool_calls:
                return msg.content or "(Done)"

            for tc in msg.tool_calls:
                tool_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {"raw_arguments": tc.function.arguments}

                status_callback(f"Waiting for approval: {tool_name}")
                approved = await approve_callback(tool_name, args)

                if not approved:
                    tool_output = "User cancelled this action."
                else:
                    status_callback(f"Running {tool_name} in Resolve...")
                    try:
                        tool_output = await self.mcp.call_tool(tool_name, args)
                    except Exception as exc:
                        tool_output = f"ResolveMCP Error: {exc}"

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_output,
                    }
                )
