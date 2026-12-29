"""
Strata-X — Zero-dependency Web Control Room for the local llama-server engine.

Powered by strata_core: shares the exact same universal hardware auto-profiler,
split P-core/SMT affinity masks, EcoQoS + memory priority acceleration,
inference-aware auto-prewarmer, and 1-click empirical auto-tuner.

Stdlib only (zero pip installs required).
"""

from __future__ import annotations

import argparse
import http.client
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import strata_agent
import strata_core as core

DASHBOARD_HTML = os.path.join(HERE, "dashboard.html")
CONFIG_PATH = os.path.join(HERE, "config.json")
BENCH_PATH = os.path.join(HERE, "bench-history.json")
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

ENGINE: core.EngineController | None = None
AGENT: strata_agent.NightAgentController | None = None
UI_PORT = 8090
NO_ENGINE = False


class ApiHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, status: int, ctype: str, body: bytes, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj, status: int = 200):
        self._send(
            status,
            "application/json; charset=utf-8",
            json.dumps(obj, ensure_ascii=False).encode("utf-8"),
        )

    def _read_body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8", "replace") or "{}")
        except Exception:
            return {}

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        eng = ENGINE
        assert eng is not None
        if path in ("/", "/index.html"):
            try:
                with open(DASHBOARD_HTML, "rb") as f:
                    self._send(200, "text/html; charset=utf-8", f.read())
            except Exception:
                self._send(500, "text/plain", b"dashboard.html not found next to strata-x.py")
        elif path == "/api/state":
            payload = eng.state_payload(ui_port=UI_PORT)
            payload["agent"] = AGENT.state_dict(compact=True) if AGENT is not None else {}
            self._send_json(payload)
        elif path == "/api/agent":
            self._send_json(AGENT.state_dict(compact=False) if AGENT is not None else {})
        elif path == "/api/models":
            self._send_json({"models": eng.models(force=True)})
        elif path == "/api/hardware":
            self._send_json(eng.hw.to_dict())
        else:
            self._send(404, "application/json", b'{"error":"not found"}')

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        eng = ENGINE
        assert eng is not None

        if path == "/api/settings":
            body = self._read_body()
            ok = eng.set_setting(str(body.get("key", "")), body.get("value"))
            self._send_json({"ok": ok, "dirty": eng.dirty})
        elif path == "/api/apply":
            eng.start(save=True)
            self._send_json({"ok": True})
        elif path == "/api/stop":
            eng.stop()
            eng.logs.append("[STANDBY] Engine stopped via dashboard. Press Start to reload.")
            self._send_json({"ok": True})
        elif path == "/api/start":
            eng.start(save=True)
            self._send_json({"ok": True})
        elif path == "/api/preset":
            body = self._read_body()
            eng.apply_preset(int(body.get("num", 1)))
            self._send_json({"ok": True})
        elif path == "/api/model":
            body = self._read_body()
            ok = eng.select_model(str(body.get("path", "")))
            self._send_json({"ok": ok})
        elif path == "/api/prewarm":
            eng.prewarm_async(auto=False)
            self._send_json({"ok": True})
        elif path == "/api/bench":
            eng.bench_async()
            self._send_json({"ok": True})
        elif path == "/api/autotune":
            eng.autotune_async()
            self._send_json({"ok": True})
        elif path == "/api/verify":
            eng.verify_async()
            self._send_json({"ok": True})
        elif path == "/api/agent/start":
            body = self._read_body()
            if AGENT is None:
                self._send_json({"ok": False, "error": "Agent unavailable"}, status=500)
                return
            ok, msg = AGENT.start_run(
                workspace=str(body.get("workspace") or "./projects/night-app"),
                goal=str(body.get("goal") or ""),
                test_cmd=str(body.get("test_cmd") or ""),
                max_tasks=int(body.get("max_tasks") or 8),
                max_steps_per_task=int(body.get("max_steps") or 12),
                git_checkpoint=bool(body.get("git_checkpoint", True)),
                resume=bool(body.get("resume", False)),
            )
            self._send_json({"ok": ok, "message": msg}, status=200 if ok else 400)
        elif path == "/api/agent/stop":
            if AGENT is not None:
                AGENT.stop_run()
            self._send_json({"ok": True})
        elif path == "/api/agent/open":
            body = self._read_body()
            raw_ws = str(body.get("workspace") or (AGENT.workspace if AGENT else "") or "./projects/night-app")
            target = strata_agent.resolve_requested_workspace(raw_ws, "", PROJECT_ROOT)
            if not os.path.isdir(target):
                parent = os.path.dirname(target)
                target = parent if os.path.isdir(parent) else PROJECT_ROOT
            try:
                if core.IS_WINDOWS:
                    os.startfile(target)  # type: ignore[attr-defined]
                elif core.IS_MACOS:
                    subprocess.Popen(["open", target])
                else:
                    subprocess.Popen(["xdg-open", target])
                self._send_json({"ok": True, "path": target})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e), "path": target}, status=500)
        elif path == "/api/chat":
            self._chat_proxy(self._read_body())
        else:
            self._send(404, "application/json", b'{"error":"not found"}')

    def _chat_proxy(self, body: dict):
        eng = ENGINE
        assert eng is not None
        messages = list(body.get("messages", []))
        sys_prompt = str(body.get("system", "")).strip()
        if sys_prompt and (not messages or messages[0].get("role") != "system"):
            messages.insert(0, {"role": "system", "content": sys_prompt})

        payload = {
            "model": eng.active_alias,
            "messages": messages,
            "stream": bool(body.get("stream", True)),
            "temperature": float(body.get("temperature", 0.7)),
            "max_tokens": int(body.get("max_tokens", 512)),
        }
        if payload["stream"]:
            payload["stream_options"] = {"include_usage": True}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {eng.api_key}",
            "Accept": "text/event-stream" if payload["stream"] else "application/json",
        }
        connect_host = "127.0.0.1" if eng.host in ("0.0.0.0", "::", "") else eng.host
        try:
            conn = http.client.HTTPConnection(connect_host, eng.port, timeout=900)
            conn.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers,
            )
            resp = conn.getresponse()
        except Exception as e:
            self._send_json({"error": f"Engine unreachable: {e}"}, status=502)
            return

        if resp.status != 200:
            data = resp.read()
            conn.close()
            self._send(resp.status, "application/json", data)
            return

        if not payload["stream"]:
            data = resp.read()
            conn.close()
            self._send(200, "application/json", data)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while True:
                line = resp.fp.readline()
                if not line:
                    break
                self.wfile.write(line)
                self.wfile.flush()
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    global ENGINE, AGENT, UI_PORT, NO_ENGINE

    parser = argparse.ArgumentParser(description="Strata-X — Universal Web Control Room for llama-server")
    parser.add_argument("-m", "--model", help="Path to .gguf model")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="Directory to scan for .gguf models")
    parser.add_argument("--llama-exe", help="Explicit path to llama-server binary")
    parser.add_argument("--api-key", help="API key (defaults to config.json or 'strata-local')")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for llama-server")
    parser.add_argument("--port", type=int, default=8090, help="Dashboard HTTP port (default: 8090)")
    parser.add_argument("--engine-port", type=int, default=8080, help="llama-server port (default: 8080)")
    parser.add_argument("--alias", help="Model alias exposed via /v1/models (or 'auto')")
    parser.add_argument("--ctx", type=int, help="Override context size")
    parser.add_argument("--threads", type=int, help="Override decode thread count")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--no-engine", action="store_true", help="Attach to an already running llama-server")
    args = parser.parse_args()

    UI_PORT = args.port
    NO_ENGINE = args.no_engine

    core.enable_high_res_timer()
    ENGINE = core.EngineController(
        models_dir=args.models_dir,
        config_path=CONFIG_PATH,
        bench_path=BENCH_PATH,
        llama_exe=args.llama_exe,
        model_path=args.model,
        host=args.host,
        port=args.engine_port,
        api_key=args.api_key,
        alias=args.alias,
        ctx=args.ctx,
        threads=args.threads,
    )
    AGENT = strata_agent.NightAgentController(engine_getter=lambda: ENGINE)
    _handler_ref = None
    if not NO_ENGINE:
        _handler_ref = core.register_exit_cleanup(ENGINE)

    stop_poll = threading.Event()

    def _poll_loop():
        while not stop_poll.is_set():
            try:
                ENGINE.poll_once()
            except Exception:
                pass
            time.sleep(0.9)

    threading.Thread(target=_poll_loop, daemon=True).start()
    if not NO_ENGINE:
        ENGINE.start(save=False)

    server = Server(("127.0.0.1", args.port), ApiHandler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"[STRATA-X] Hardware   -> {ENGINE.hw.cpu_name} | {ENGINE.hw.summary_badge()} | {ENGINE.hw.ram_total_gb:.1f} GB RAM")
    print(f"[STRATA-X] Dashboard  -> {url}")
    print(f"[STRATA-X] Engine API -> {ENGINE.engine_base_url}/v1  (model: {ENGINE.active_alias})")
    if not args.no_open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if AGENT is not None:
            AGENT.stop_run()
        stop_poll.set()
        server.shutdown()
        if not NO_ENGINE:
            ENGINE.shutdown_all()
        core.disable_high_res_timer()


if __name__ == "__main__":
    main()
