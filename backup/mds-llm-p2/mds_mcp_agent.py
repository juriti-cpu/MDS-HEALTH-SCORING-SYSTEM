#!/usr/bin/env python3
"""
MDS MCP Agent — Connects the Qwen LLM to existing MCP servers.
================================================================

This module acts as an **MCP client** that:
  1. Connects to existing MCP servers (CDETS_expert, mds-intern-docs, Confluence)
  2. Discovers all available tools from each server
  3. Uses the Qwen 2.5 model (via llama-server /v1/chat/completions) as the
     reasoning engine in a tool-calling agent loop
  4. The LLM decides which MCP tools to call, results are fed back, and the
     LLM produces a final answer

Architecture:
  ┌───────────┐       ┌──────────────┐       ┌─────────────────────┐
  │  User /   │──────▶│  Qwen LLM    │──────▶│  MCP Servers        │
  │  custom.py│       │  (llama.cpp) │       │  ├─ CDETS_expert    │
  │           │◀──────│              │◀──────│  ├─ mds-intern-docs │
  └───────────┘       └──────────────┘       │  └─ Confluence Wiki │
                                             └─────────────────────┘

MCP Server Configurations (from .vscode/mcp.json):
  - mds-intern-docs:  stdio via /auto/smxpert/bin/smx serve mds-intern-docs
  - CDETS_expert:     stdio via /auto/smxpert/bin/smx serve CDETS_expert
  - Confluence-Wiki:  HTTP  via http://64.104.135.135:8101/mcp

Requirements:
  - Python 3.10+  (use mcp_venv)
  - pip: mcp[cli] requests
  - A running llama-server with Qwen model

Usage:
  # Interactive CLI:
  python3 mds_mcp_agent.py --query "search CDETS for slow drain bugs on MDS 9700"

  # As a library from other Python code:
  from mds_mcp_agent import MCPAgent
  agent = MCPAgent()
  await agent.connect()
  result = await agent.run("What MDS docs cover FSPF troubleshooting?")
  await agent.disconnect()
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import requests
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamablehttp_client

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("mds-mcp-agent")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LLM_BASE_URL = os.environ.get(
    "MDS_LLM_URL", "http://173.39.32.144:8080"
)
LLM_CHAT_ENDPOINT = LLM_BASE_URL.rstrip("/") + "/v1/chat/completions"
LLM_TIMEOUT = int(os.environ.get("MDS_LLM_TIMEOUT", "120"))
LLM_MODEL = os.environ.get("MDS_LLM_MODEL", "qwen2.5-3b-instruct")

# Max tool-call rounds before forcing a final answer
MAX_TOOL_ROUNDS = 5

# MCP Server definitions — mirrors .vscode/mcp.json
MCP_SERVERS: dict[str, dict[str, Any]] = {
    "mds-intern-docs": {
        "type": "stdio",
        "command": "/auto/smxpert/bin/smx",
        "args": ["serve", "mds-intern-docs"],
        "description": "MDS internal documentation, guides, and troubleshooting notes",
    },
    "CDETS_expert": {
        "type": "stdio",
        "command": "/auto/smxpert/bin/smx",
        "args": ["serve", "CDETS_expert"],
        "description": "Cisco CDETS/DDTS bug database — search, classify, investigate bugs",
    },
    "Confluence-Wiki": {
        "type": "http",
        "url": "http://64.104.135.135:8101/mcp",
        "description": "Confluence wiki — search pages, read content, create/update pages",
    },
}

# System prompt for the Qwen agent
SYSTEM_PROMPT = """\
You are an expert Cisco MDS Storage Networking engineer with access to external tools.
You have deep knowledge of NX-OS MDS platform, Fibre Channel protocols (FLOGI, FCNS, \
RSCN, FSPF, FCDomain), Zoning, SFP diagnostics, slow-drain troubleshooting, and OBFL.

You have access to the following tools — use them when you need information:
{tool_descriptions}

IMPORTANT RULES:
1. When you need to look up a bug, search CDETS, or find documentation, USE the tools. \
Do NOT guess.
2. To call a tool, respond with EXACTLY this JSON format on a line by itself:
   TOOL_CALL: {{"tool": "<server>/<tool_name>", "arguments": {{...}}}}
3. You may call multiple tools sequentially. After each tool result, decide if you need \
more info or can give a final answer.
4. When you have enough information, give your final answer directly (no TOOL_CALL).
5. Keep answers concise and actionable. Include NX-OS CLI commands when relevant.
6. If a tool call fails, try an alternative approach or explain what went wrong."""


# ===================================================================
# Data classes
# ===================================================================
@dataclass
class ToolInfo:
    """Metadata for one MCP tool."""
    server_name: str
    tool_name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)

    @property
    def qualified_name(self) -> str:
        return f"{self.server_name}/{self.tool_name}"


@dataclass
class ServerConnection:
    """Holds a live MCP server connection."""
    name: str
    config: dict[str, Any]
    session: ClientSession | None = None
    tools: list[ToolInfo] = field(default_factory=list)
    # Context managers we need to keep alive
    _cm_stack: list[Any] = field(default_factory=list)


# ===================================================================
# MCPAgent
# ===================================================================
class MCPAgent:
    """
    Agent that connects to MCP servers and uses Qwen as the reasoning LLM.
    """

    def __init__(
        self,
        servers: dict[str, dict[str, Any]] | None = None,
        llm_url: str | None = None,
        llm_model: str | None = None,
        max_rounds: int = MAX_TOOL_ROUNDS,
        verbose: bool = False,
    ):
        self.server_configs = servers or MCP_SERVERS
        self.llm_url = (llm_url or LLM_CHAT_ENDPOINT).rstrip("/")
        if "/v1/chat/completions" not in self.llm_url:
            self.llm_url = self.llm_url.rstrip("/") + "/v1/chat/completions"
        self.llm_model = llm_model or LLM_MODEL
        self.max_rounds = max_rounds
        self.verbose = verbose

        self._connections: dict[str, ServerConnection] = {}
        self._all_tools: dict[str, ToolInfo] = {}  # qualified_name -> ToolInfo

    # ── Connection management ─────────────────────────────────────

    async def connect(self, server_names: list[str] | None = None):
        """
        Connect to MCP servers and discover their tools.

        Args:
            server_names: Which servers to connect to (default: all configured).
        """
        targets = server_names or list(self.server_configs.keys())

        for name in targets:
            if name not in self.server_configs:
                log.warning("Unknown server '%s', skipping", name)
                continue
            try:
                conn = await self._connect_one(name)
                self._connections[name] = conn
                for tool in conn.tools:
                    self._all_tools[tool.qualified_name] = tool
                log.info(
                    "Connected to '%s': %d tools discovered", name, len(conn.tools)
                )
            except Exception as exc:
                log.error("Failed to connect to '%s': %s", name, exc)

        log.info(
            "Agent ready: %d servers, %d total tools",
            len(self._connections),
            len(self._all_tools),
        )

    async def _connect_one(self, name: str) -> ServerConnection:
        """Connect to a single MCP server."""
        cfg = self.server_configs[name]
        conn = ServerConnection(name=name, config=cfg)

        if cfg.get("type") == "http":
            # Streamable HTTP / SSE transport
            url = cfg["url"]
            cm = streamablehttp_client(url)
            read_stream, write_stream, _ = await cm.__aenter__()
            conn._cm_stack.append(cm)

            session_cm = ClientSession(read_stream, write_stream)
            session = await session_cm.__aenter__()
            conn._cm_stack.append(session_cm)
            await session.initialize()
            conn.session = session

        else:
            # stdio transport
            params = StdioServerParameters(
                command=cfg["command"],
                args=cfg.get("args", []),
                env=cfg.get("env"),
            )
            cm = stdio_client(params)
            read_stream, write_stream = await cm.__aenter__()
            conn._cm_stack.append(cm)

            session_cm = ClientSession(read_stream, write_stream)
            session = await session_cm.__aenter__()
            conn._cm_stack.append(session_cm)
            await session.initialize()
            conn.session = session

        # Discover tools
        tools_result = await conn.session.list_tools()
        for t in tools_result.tools:
            conn.tools.append(ToolInfo(
                server_name=name,
                tool_name=t.name,
                description=t.description or "(no description)",
                input_schema=t.inputSchema if hasattr(t, "inputSchema") else {},
            ))

        return conn

    async def disconnect(self):
        """Gracefully disconnect from all MCP servers."""
        for name, conn in list(self._connections.items()):
            for cm in reversed(conn._cm_stack):
                try:
                    await asyncio.wait_for(
                        cm.__aexit__(None, None, None), timeout=5.0
                    )
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    log.debug("Timeout closing %s context, forcing", name)
                except Exception as exc:
                    log.debug("Error closing %s context: %s", name, exc)
            conn.session = None
            conn._cm_stack.clear()
            conn.tools.clear()
        self._connections.clear()
        self._all_tools.clear()
        log.info("All MCP connections closed")

    # ── Tool calling ──────────────────────────────────────────────

    async def call_tool(self, qualified_name: str, arguments: dict[str, Any]) -> str:
        """
        Call an MCP tool by its qualified name (server/tool_name).

        Returns the tool result as a string.
        """
        tool = self._all_tools.get(qualified_name)
        if tool is None:
            return f"Error: Unknown tool '{qualified_name}'. Available: {list(self._all_tools.keys())}"

        conn = self._connections.get(tool.server_name)
        if conn is None or conn.session is None:
            return f"Error: Server '{tool.server_name}' not connected"

        try:
            result = await conn.session.call_tool(tool.tool_name, arguments)
            # Extract text from the result
            parts = []
            for content in result.content:
                if hasattr(content, "text"):
                    parts.append(content.text)
                elif hasattr(content, "data"):
                    parts.append(str(content.data))
                else:
                    parts.append(str(content))
            return "\n".join(parts) if parts else "(empty result)"
        except Exception as exc:
            return f"Error calling tool '{qualified_name}': {exc}"

    # ── LLM interaction ───────────────────────────────────────────

    def _build_tool_descriptions(self) -> str:
        """Build a text block describing all available tools for the system prompt."""
        lines = []
        for qname, tool in sorted(self._all_tools.items()):
            desc = tool.description.split("\n")[0][:200]  # First line, truncated
            params = tool.input_schema.get("properties", {})
            required = tool.input_schema.get("required", [])
            param_parts = []
            for pname, pinfo in params.items():
                ptype = pinfo.get("type", "any")
                pdesc = pinfo.get("description", "")[:80]
                req_tag = " (required)" if pname in required else ""
                param_parts.append(f"    - {pname}: {ptype}{req_tag} — {pdesc}")
            param_block = "\n".join(param_parts) if param_parts else "    (no parameters)"
            lines.append(f"  {qname}: {desc}\n{param_block}")
        return "\n\n".join(lines) if lines else "  (no tools available)"

    def _call_llm(self, messages: list[dict[str, str]]) -> str:
        """Call the Qwen model via OpenAI-compatible chat endpoint."""
        payload = {
            "model": self.llm_model,
            "messages": messages,
            "max_tokens": 1024,
            "temperature": 0.2,
            "stop": ["\n\n\n"],
        }

        if self.verbose:
            log.info("LLM request: %d messages", len(messages))

        try:
            resp = requests.post(
                self.llm_url,
                json=payload,
                timeout=LLM_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return content.strip()
        except Exception as exc:
            log.error("LLM call failed: %s", exc)
            return f"(LLM error: {exc})"

    def _parse_tool_call(self, text: str) -> tuple[str, dict[str, Any]] | None:
        """
        Parse a TOOL_CALL from the LLM response.
        Expected format: TOOL_CALL: {"tool": "server/name", "arguments": {...}}
        """
        # Look for TOOL_CALL pattern anywhere in the text
        pattern = r'TOOL_CALL:\s*(\{.*\})'
        match = re.search(pattern, text, re.DOTALL)
        if not match:
            return None

        try:
            call_data = json.loads(match.group(1))
            tool_name = call_data.get("tool", "")
            arguments = call_data.get("arguments", {})
            if not tool_name:
                return None
            return tool_name, arguments
        except (json.JSONDecodeError, KeyError):
            return None

    # ── Agent loop ────────────────────────────────────────────────

    async def run(self, query: str) -> str:
        """
        Run the agent loop: send query to Qwen, handle tool calls, return final answer.

        Args:
            query: The user's question or task.

        Returns:
            The final answer string from the LLM.
        """
        if not self._connections:
            return "Error: No MCP servers connected. Call agent.connect() first."

        tool_descs = self._build_tool_descriptions()
        system_msg = SYSTEM_PROMPT.format(tool_descriptions=tool_descs)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": query},
        ]

        for round_num in range(1, self.max_rounds + 1):
            if self.verbose:
                log.info("── Agent round %d/%d ──", round_num, self.max_rounds)

            response = self._call_llm(messages)

            if self.verbose:
                log.info("LLM response:\n%s", response[:500])

            # Check if the LLM wants to call a tool
            tool_call = self._parse_tool_call(response)

            if tool_call is None:
                # No tool call → this is the final answer
                # Strip any leftover TOOL_CALL fragments
                final = re.sub(r'TOOL_CALL:.*', '', response, flags=re.DOTALL).strip()
                return final if final else response

            tool_name, arguments = tool_call
            log.info("Tool call [round %d]: %s(%s)", round_num, tool_name, json.dumps(arguments)[:200])

            # Execute the tool
            tool_result = await self.call_tool(tool_name, arguments)

            if self.verbose:
                log.info("Tool result: %s", tool_result[:500])

            # Truncate tool result to keep context manageable for small models
            _trunc_result = tool_result[:2000]
            if len(tool_result) > 2000:
                _trunc_result += "\n... (truncated, {} total chars)".format(len(tool_result))

            # Add the assistant's response and tool result to conversation
            messages.append({"role": "assistant", "content": response})
            messages.append({
                "role": "user",
                "content": (
                    f"Tool result from {tool_name}:\n"
                    f"```\n{_trunc_result}\n```\n\n"
                    "Based on this result, either call another tool or give your final answer."
                ),
            })

        # Max rounds exhausted — ask for final answer
        messages.append({
            "role": "user",
            "content": "Maximum tool rounds reached. Please give your final answer now based on all information gathered.",
        })
        return self._call_llm(messages)

    # ── Convenience methods ───────────────────────────────────────

    def get_connected_servers(self) -> dict[str, int]:
        """Return connected servers and their tool counts."""
        return {name: len(conn.tools) for name, conn in self._connections.items()}

    def get_all_tools(self) -> list[dict[str, str]]:
        """Return a list of all available tools with metadata."""
        return [
            {
                "qualified_name": t.qualified_name,
                "server": t.server_name,
                "tool": t.tool_name,
                "description": t.description[:200],
            }
            for t in self._all_tools.values()
        ]


# ===================================================================
# Standalone runner (for CLI use and testing)
# ===================================================================
async def _interactive_session(agent: MCPAgent):
    """Run an interactive Q&A session."""
    print("\n" + "=" * 70)
    print("  MDS MCP Agent — Interactive Session")
    print("  Connected servers: {}".format(
        ", ".join(f"{k} ({v} tools)" for k, v in agent.get_connected_servers().items())
    ))
    print("  Type 'quit' to exit, 'tools' to list tools")
    print("=" * 70 + "\n")

    while True:
        try:
            query = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break
        if query.lower() == "tools":
            for t in agent.get_all_tools():
                print(f"  {t['qualified_name']}: {t['description']}")
            print()
            continue

        print("\n[Agent thinking...]\n")
        result = await agent.run(query)
        print(f"\nAgent> {result}\n")


async def _run_query(agent: MCPAgent, query: str):
    """Run a single query and print the result."""
    result = await agent.run(query)
    print(result)


async def _main():
    parser = argparse.ArgumentParser(
        description="MDS MCP Agent — Connect Qwen LLM to existing MCP servers"
    )
    parser.add_argument(
        "--query", "-q", type=str, default=None,
        help="Single query to run (interactive mode if omitted)"
    )
    parser.add_argument(
        "--servers", "-s", nargs="*", default=None,
        help="Which MCP servers to connect (default: all). "
             "Options: mds-intern-docs, CDETS_expert, Confluence-Wiki"
    )
    parser.add_argument(
        "--llm-url", type=str, default=None,
        help="Override LLM server URL (default: {})".format(LLM_BASE_URL)
    )
    parser.add_argument(
        "--llm-model", type=str, default=None,
        help="Override LLM model name (default: {})".format(LLM_MODEL)
    )
    parser.add_argument(
        "--max-rounds", type=int, default=MAX_TOOL_ROUNDS,
        help="Max tool-call rounds (default: {})".format(MAX_TOOL_ROUNDS)
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose logging (show LLM requests/responses)"
    )
    parser.add_argument(
        "--list-tools", action="store_true",
        help="Connect and list all available tools, then exit"
    )
    args = parser.parse_args()

    # Build LLM URL
    llm_url = args.llm_url or LLM_BASE_URL

    agent = MCPAgent(
        llm_url=llm_url,
        llm_model=args.llm_model,
        max_rounds=args.max_rounds,
        verbose=args.verbose,
    )

    try:
        await agent.connect(args.servers)

        if args.list_tools:
            print("\nAvailable MCP Tools:")
            print("-" * 70)
            for t in agent.get_all_tools():
                print("  {} ({})".format(t["qualified_name"], t["server"]))
                print("    {}".format(t["description"]))
            print("-" * 70)
            print("Total: {} tools".format(len(agent.get_all_tools())))
            return

        if args.query:
            await _run_query(agent, args.query)
        else:
            await _interactive_session(agent)

    finally:
        await agent.disconnect()


def main():
    asyncio.run(_main())


if __name__ == "__main__":
    main()
