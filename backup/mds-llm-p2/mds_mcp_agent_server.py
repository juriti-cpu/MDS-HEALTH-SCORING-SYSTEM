#!/usr/bin/env python3
"""
MDS MCP Agent HTTP Server
===========================
A lightweight HTTP server that wraps the MCP agent, providing two endpoints:

  POST /completion       — llama-server-compatible endpoint (proxied to Qwen)
  POST /v1/mcp/query     — MCP-enriched agent endpoint (Qwen + MCP tools)
  GET  /health           — Health check

This allows mds_ai_custom.py (Python 3.5 on NX-OS) to call the MCP agent
via simple HTTP requests without needing the MCP SDK.

Usage:
  source mcp_venv/bin/activate
  python3 mds_mcp_agent_server.py [--port 8091] [--qwen-port 8090]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread

import requests

from mds_mcp_agent import MCPAgent, MCP_SERVERS

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("mcp-agent-server")

# ---------------------------------------------------------------------------
# Globals — set during startup
# ---------------------------------------------------------------------------
_agent: MCPAgent | None = None
_loop: asyncio.AbstractEventLoop | None = None
_qwen_url: str = ""  # e.g. http://localhost:8090
_qwen_manager: "QwenManager | None" = None
_qwen_stop_after_request: bool = False
_server_stop_after_request: bool = False
_http_server: HTTPServer | None = None


# ===================================================================
# QwenManager — on-demand LLM lifecycle
# ===================================================================


class QwenManager:
    """
    Manages the Qwen llama-server process lifecycle.

    - Starts Qwen on the first request after it has been idle/stopped.
    - Shuts Qwen down automatically after `idle_timeout` seconds of no requests.
    - If Qwen is already running when first needed (started externally), it
      is used as-is and will NOT be stopped by the idle watchdog (we only
      own processes we started ourselves).
    - Set idle_timeout=0 to disable auto-shutdown (always keep running).
    """

    def __init__(
        self,
        qwen_url: str,
        model_path: str | None,
        llama_bin: str | None,
        llama_libs: str | None,
        host: str,
        port: int,
        ctx_size: int = 4096,
        threads: int = 4,
        idle_timeout: int = 300,
        startup_timeout: int = 60,
    ):
        self._qwen_url = qwen_url
        self._model_path = model_path
        self._llama_bin = llama_bin
        self._llama_libs = llama_libs
        self._host = host
        self._port = port
        self._ctx_size = ctx_size
        self._threads = threads
        self._idle_timeout = idle_timeout
        self._startup_timeout = startup_timeout

        self._process: subprocess.Popen | None = None  # only set if we started it
        self._last_use: float = 0.0
        self._lock = threading.Lock()

        # Start idle watchdog
        t = threading.Thread(target=self._idle_watchdog, daemon=True, name="qwen-watchdog")
        t.start()
        log.info(
            "QwenManager ready (idle_timeout=%ds, can_autostart=%s)",
            idle_timeout, self.can_autostart,
        )

    @property
    def can_autostart(self) -> bool:
        """True when we have enough config to launch the process ourselves."""
        return bool(self._model_path and self._llama_bin)

    def ensure_running(self):
        """
        Ensure Qwen is healthy before forwarding a request.
        Starts the process if needed. Updates last-use timestamp.
        Raises RuntimeError if Qwen cannot be started.
        """
        self._last_use = time.time()

        if self._is_healthy():
            return  # fast path — already up

        with self._lock:
            if self._is_healthy():
                return  # another thread started it while we waited for the lock

            if not self.can_autostart:
                raise RuntimeError(
                    "Qwen is not running and auto-start is not configured. "
                    "Start it manually or pass --qwen-model and --llama-bin."
                )

            log.info("Qwen not running — starting on demand...")
            self._start()

    def stop(self):
        """Stop the Qwen process (only if we started it)."""
        with self._lock:
            proc = self._process
            if proc is None or proc.poll() is not None:
                self._process = None
                return
            log.info("Stopping Qwen (PID %d)...", proc.pid)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            self._process = None
            log.info("Qwen stopped")

    @property
    def status(self) -> dict:
        """Return a status dict for the /health endpoint."""
        managed = self._process is not None and self._process.poll() is None
        healthy = self._is_healthy()
        idle_secs = round(time.time() - self._last_use, 1) if self._last_use > 0 else None
        return {
            "healthy": healthy,
            "managed_pid": self._process.pid if managed else None,
            "idle_sec": idle_secs,
            "idle_timeout_sec": self._idle_timeout,
        }

    # ── Internal ──────────────────────────────────────────────────

    def _is_healthy(self) -> bool:
        try:
            r = requests.get(f"{self._qwen_url}/health", timeout=2)
            return r.ok and r.json().get("status") == "ok"
        except Exception:
            return False

    def _start(self):
        """Launch Qwen and block until it is healthy or timeout."""
        env = os.environ.copy()
        if self._llama_libs:
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = (
                f"{self._llama_libs}:{existing}" if existing else self._llama_libs
            )

        cmd = [
            self._llama_bin,
            "-m", self._model_path,
            "--host", "0.0.0.0",
            "--port", str(self._port),
            "-c", str(self._ctx_size),
            "-t", str(self._threads),
        ]
        log.info("Launching: %s", " ".join(cmd))

        self._process = subprocess.Popen(
            cmd, env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        deadline = time.time() + self._startup_timeout
        while time.time() < deadline:
            if self._is_healthy():
                log.info("Qwen ready (PID %d)", self._process.pid)
                return
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"Qwen process exited prematurely (code {self._process.returncode})"
                )
            time.sleep(1)

        self._process.kill()
        self._process = None
        raise RuntimeError(
            f"Qwen did not become healthy within {self._startup_timeout}s"
        )

    def _idle_watchdog(self):
        """Background thread — stops Qwen after idle_timeout of no requests."""
        while True:
            time.sleep(30)  # check every 30 s
            if self._idle_timeout <= 0:
                continue
            proc = self._process
            if proc is None or proc.poll() is not None:
                self._process = None
                continue
            if self._last_use == 0.0:
                continue
            idle = time.time() - self._last_use
            if idle >= self._idle_timeout:
                log.info(
                    "Qwen idle for %.0fs >= %ds timeout — shutting down",
                    idle, self._idle_timeout,
                )
                self.stop()


class AgentHTTPHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the MCP agent server."""

    def log_message(self, format, *args):
        """Use Python logging instead of stderr."""
        log.info(format, *args)

    def _send_json(self, status: int, data: dict):
        """Send a JSON response."""
        body = json.dumps(data).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client disconnected — safe to ignore

    def _read_body(self) -> bytes:
        """Read the request body."""
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length else b""

    def _maybe_stop_qwen_after_request(self):
        """Optional strict mode: stop Qwen right after serving a request."""
        if not _qwen_stop_after_request:
            return
        if _qwen_manager is None:
            return
        try:
            _qwen_manager.stop()
        except Exception as e:
            log.warning("Post-request Qwen stop failed: %s", e)

    def _maybe_stop_http_server_after_request(self):
        """Optional strict mode: stop HTTP server after one handled request."""
        if not _server_stop_after_request:
            return
        if _http_server is None:
            return

        def _shutdown_later():
            # Delay a bit so response flush can complete first.
            time.sleep(0.05)
            try:
                _http_server.shutdown()
            except Exception as e:
                log.warning("Post-request HTTP shutdown failed: %s", e)

        t = threading.Thread(target=_shutdown_later, daemon=True, name="http-stop-after-request")
        t.start()

    # ── GET handlers ──────────────────────────────────────────────

    def do_GET(self):
        if self.path == "/health":
            connected = {}
            if _agent:
                connected = _agent.get_connected_servers()
            qwen_status = _qwen_manager.status if _qwen_manager else {}
            self._send_json(200, {
                "status": "ok",
                "mcp_servers": connected,
                "qwen_url": _qwen_url,
                "qwen": qwen_status,
                "qwen_stop_after_request": bool(_qwen_stop_after_request),
            })
        else:
            self._send_json(404, {"error": "Not found"})

    # ── POST handlers ─────────────────────────────────────────────

    def do_POST(self):
        if self.path == "/completion":
            self._handle_completion()
        elif self.path == "/v1/mcp/query":
            self._handle_mcp_query()
        elif self.path == "/v1/chat/completions":
            self._handle_chat_proxy()
        else:
            self._send_json(404, {"error": "Not found"})

    def _handle_completion(self):
        """
        Proxy /completion requests to Qwen's /completion endpoint.
        This keeps backward compatibility with the existing mds_ai_custom.py
        prompt format.
        """
        try:
            if _qwen_manager:
                _qwen_manager.ensure_running()

            body = self._read_body()
            payload = json.loads(body) if body else {}

            # Forward to Qwen
            resp = requests.post(
                f"{_qwen_url}/completion",
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            self._send_json(resp.status_code, resp.json())

        except requests.exceptions.Timeout:
            self._send_json(504, {"error": "Qwen server timeout"})
        except requests.exceptions.ConnectionError:
            self._send_json(502, {"error": "Cannot reach Qwen server"})
        except Exception as e:
            log.error("/completion error: %s", e)
            self._send_json(500, {"error": str(e)})
        finally:
            self._maybe_stop_qwen_after_request()
            self._maybe_stop_http_server_after_request()

    def _handle_chat_proxy(self):
        """
        Proxy /v1/chat/completions to Qwen (no MCP tools).
        """
        try:
            if _qwen_manager:
                _qwen_manager.ensure_running()

            body = self._read_body()
            payload = json.loads(body) if body else {}

            resp = requests.post(
                f"{_qwen_url}/v1/chat/completions",
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            self._send_json(resp.status_code, resp.json())

        except requests.exceptions.Timeout:
            self._send_json(504, {"error": "Qwen server timeout"})
        except Exception as e:
            log.error("/v1/chat/completions error: %s", e)
            self._send_json(500, {"error": str(e)})
        finally:
            self._maybe_stop_qwen_after_request()
            self._maybe_stop_http_server_after_request()

    def _handle_mcp_query(self):
        """
        MCP-enriched query endpoint.

        Request body:
          {
            "query": "Search CDETS for slow drain bugs on MDS 9700",
            "servers": ["CDETS_expert", "Confluence-Wiki"],  // optional
            "max_rounds": 3                                  // optional
          }

        Response:
          {
            "answer": "...",
            "rounds": 2,
            "tools_called": ["CDETS_expert/smx_rag_search_6a55"],
            "elapsed_sec": 12.3
          }
        """
        if _agent is None:
            self._send_json(503, {"error": "MCP agent not initialized"})
            return

        try:
            body = self._read_body()
            payload = json.loads(body) if body else {}
            query = payload.get("query", "").strip()

            if not query:
                self._send_json(400, {"error": "Missing 'query' field"})
                return

            log.info("MCP query: %s", query[:200])
            t0 = time.time()

            # Ensure Qwen is running before the agent loop calls it
            if _qwen_manager:
                _qwen_manager.ensure_running()

            # Run the agent in the asyncio event loop
            future = asyncio.run_coroutine_threadsafe(
                _agent.run(query), _loop
            )
            answer = future.result(timeout=300)  # 5-minute hard timeout

            elapsed = time.time() - t0
            log.info("MCP query completed in %.1fs", elapsed)

            self._send_json(200, {
                "answer": answer,
                "elapsed_sec": round(elapsed, 2),
            })

        except Exception as e:
            log.error("/v1/mcp/query error: %s", e)
            self._send_json(500, {"error": str(e)})
        finally:
            self._maybe_stop_qwen_after_request()
            self._maybe_stop_http_server_after_request()


# ===================================================================
# Startup
# ===================================================================

async def _init_agent(
    qwen_url: str,
    server_names: list[str] | None = None,
    verbose: bool = False,
):
    """Initialize the MCP agent and connect to servers."""
    global _agent
    agent = MCPAgent(
        llm_url=qwen_url,
        verbose=verbose,
        max_rounds=5,
    )
    await agent.connect(server_names)
    _agent = agent
    log.info("MCP agent initialized: %s", agent.get_connected_servers())


def _run_event_loop(loop: asyncio.AbstractEventLoop):
    """Run the asyncio event loop in a background thread."""
    asyncio.set_event_loop(loop)
    loop.run_forever()


def main():
    global _loop, _qwen_url, _qwen_manager, _qwen_stop_after_request
    global _server_stop_after_request, _http_server

    # ── Default paths (ADS-specific) ──────────────────────────────
    _DEFAULT_LLAMA_BIN  = "/ws/juriti-bgl/mds-llm-p1/llama.cpp/bin/llama-server"
    _DEFAULT_LLAMA_LIBS = "/ws/juriti-bgl/mds-llm-p1/llama.cpp/build/bin"
    _DEFAULT_QWEN_MODEL = "/ws/juriti-bgl/mds-llm-p1/qwen2.5-3b-instruct-q4_k_m.gguf"

    parser = argparse.ArgumentParser(
        description="MDS MCP Agent HTTP Server"
    )
    parser.add_argument(
        "--port", type=int, default=8091,
        help="Port to listen on (default: 8091)"
    )
    parser.add_argument(
        "--qwen-port", type=int, default=8090,
        help="Qwen llama-server port (default: 8090)"
    )
    parser.add_argument(
        "--qwen-host", type=str, default="localhost",
        help="Qwen llama-server host (default: localhost)"
    )
    parser.add_argument(
        "--qwen-model", type=str, default=_DEFAULT_QWEN_MODEL,
        help=f"Path to GGUF model file for auto-start (default: {_DEFAULT_QWEN_MODEL})"
    )
    parser.add_argument(
        "--llama-bin", type=str, default=_DEFAULT_LLAMA_BIN,
        help=f"Path to llama-server binary (default: {_DEFAULT_LLAMA_BIN})"
    )
    parser.add_argument(
        "--llama-libs", type=str, default=_DEFAULT_LLAMA_LIBS,
        help=f"LD_LIBRARY_PATH addition for llama-server (default: {_DEFAULT_LLAMA_LIBS})"
    )
    parser.add_argument(
        "--qwen-idle-timeout", type=int, default=300,
        help="Seconds of inactivity before Qwen is shut down (0=never, default: 300)"
    )
    parser.add_argument(
        "--qwen-stop-after-request", action="store_true",
        help="Stop Qwen immediately after each request (no keep-warm)."
    )
    parser.add_argument(
        "--server-stop-after-request", action="store_true",
        help="Stop the HTTP server after one handled POST request."
    )
    parser.add_argument(
        "--qwen-ctx", type=int, default=4096,
        help="Qwen context size tokens (default: 4096)"
    )
    parser.add_argument(
        "--qwen-threads", type=int, default=4,
        help="Qwen CPU threads (default: 4)"
    )
    parser.add_argument(
        "--servers", "-s", nargs="*", default=None,
        help="MCP servers to connect (default: all)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose logging"
    )
    args = parser.parse_args()

    _qwen_url = f"http://{args.qwen_host}:{args.qwen_port}"
    _qwen_stop_after_request = bool(args.qwen_stop_after_request)
    _server_stop_after_request = bool(args.server_stop_after_request)

    # ── Initialize QwenManager (on-demand start/stop) ─────────────
    # Validate binary/model paths only when they look like our defaults
    qwen_model  = args.qwen_model  if os.path.isfile(args.qwen_model)  else None
    llama_bin   = args.llama_bin   if os.path.isfile(args.llama_bin)   else None
    llama_libs  = args.llama_libs  if os.path.isdir(args.llama_libs)   else None

    if args.qwen_model and not qwen_model:
        log.warning("--qwen-model path not found: %s (auto-start disabled)", args.qwen_model)
    if args.llama_bin and not llama_bin:
        log.warning("--llama-bin path not found: %s (auto-start disabled)", args.llama_bin)

    _qwen_manager = QwenManager(
        qwen_url=_qwen_url,
        model_path=qwen_model,
        llama_bin=llama_bin,
        llama_libs=llama_libs,
        host=args.qwen_host,
        port=args.qwen_port,
        ctx_size=args.qwen_ctx,
        threads=args.qwen_threads,
        idle_timeout=args.qwen_idle_timeout,
    )

    # Log current Qwen state — no hard fail if not running (starts on demand)
    if _qwen_manager._is_healthy():
        log.info("Qwen already running at %s", _qwen_url)
    elif _qwen_manager.can_autostart:
        log.info(
            "Qwen not running — will start on first request "
            "(idle_timeout=%ds)", args.qwen_idle_timeout
        )
    else:
        log.warning(
            "Qwen not running and auto-start disabled. "
            "Start it manually before sending requests."
        )
    if _qwen_stop_after_request:
        log.info("Qwen strict lifecycle enabled: stop after each request")
    if _server_stop_after_request:
        log.info("HTTP strict lifecycle enabled: stop server after each request")

    # Start asyncio event loop in background thread
    _loop = asyncio.new_event_loop()
    loop_thread = Thread(target=_run_event_loop, args=(_loop,), daemon=True)
    loop_thread.start()

    # Initialize MCP agent
    log.info("Connecting to MCP servers...")
    future = asyncio.run_coroutine_threadsafe(
        _init_agent(
            qwen_url=_qwen_url,
            server_names=args.servers,
            verbose=args.verbose,
        ),
        _loop,
    )
    future.result(timeout=120)  # Wait for connections

    # Start HTTP server
    HTTPServer.allow_reuse_address = True
    server = HTTPServer(("0.0.0.0", args.port), AgentHTTPHandler)
    _http_server = server
    log.info(
        "MCP Agent Server listening on port %d  (Qwen at %s)",
        args.port, _qwen_url,
    )
    log.info("Endpoints:")
    log.info("  POST /completion          — Proxy to Qwen /completion")
    log.info("  POST /v1/chat/completions — Proxy to Qwen /v1/chat/completions")
    log.info("  POST /v1/mcp/query        — MCP-enriched agent query")
    log.info("  GET  /health              — Health check")

    def _cleanup():
        if _qwen_manager:
            _qwen_manager.stop()
        if _agent and _loop and _loop.is_running():
            future = asyncio.run_coroutine_threadsafe(
                _agent.disconnect(), _loop
            )
            try:
                future.result(timeout=10)
            except Exception:
                pass
        if _loop and _loop.is_running():
            _loop.call_soon_threadsafe(_loop.stop)

    def _shutdown(sig=None, frame=None):
        log.info("Shutting down...")
        try:
            server.shutdown()
        except Exception:
            pass
        _cleanup()
        if sig is not None:
            sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
