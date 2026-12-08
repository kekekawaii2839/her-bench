"""Gemini CLI builder: a Gemini model inside Google's Gemini CLI with the CLI's default system prompt.

Isolation (post-run audited; not an OS isolation boundary):

* fresh per-run ``GEMINI_CLI_HOME`` holding the only user ``settings.json`` (written per run), fresh home/profile/temp
  directories (no ``~/.gemini``, ``~/.env``, global ``GEMINI.md``, extensions, skills), system settings and system
  defaults redirected to non-existent files, a minimal inherited environment, and an empty workspace with no
  ``GEMINI.md``/``AGENTS.md``/``CLAUDE.md``/``.gemini``/``.env``/``.git`` in it or any ancestor;
  ``context.memoryBoundaryMarkers=[]`` (no parent memory-file traversal);
* tools: ``tools.core`` = exactly the controller MCP tool names (``mcp_<server>_container_*``), which both prevents
  registration of every built-in tool and installs an "allow listed / deny everything else" policy; ``tools.exclude``
  repeats the built-in names; only the controller server is allowed and trusted, with ``includeTools`` = the released
  container tools; approval mode ``default``; skills, hooks, agents, auto-memory, checkpointing, plan mode, todos,
  task tracker and IDE integration off;
* the controller server runs through ``gemini_mcp.py`` (``container_list`` replies wrapped as an object);
* outbound: telemetry, usage statistics, auto-update and ripgrep download off;
* every model request goes through a per-run capture relay (``GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:<port>``) that
  forwards to the Gemini API and records each request body and raw response (``api_capture.jsonl.gz``): the exact tool
  declarations, system instruction, model, thinking configuration and provider usage. The relay is also the child's
  HTTP(S) proxy: any other outbound attempt is recorded and refused (403);
* auxiliary model calls (loop detection, compression, ...) are redirected to the builder model;
* thinking level: ``modelConfigs.customOverrides`` sets ``thinkingConfig.thinkingLevel`` to the configured effort;
* authentication: ``GEMINI_API_KEY`` from the parent environment, passed only to the CLI child (blanked for the
  controller MCP child); after the run every file of the run directory (gzip decompressed) is scanned for the key.

Post-run audit over the relay capture, the CLI session JSONL and the stream-json stdout: tools sent, models requested,
thinking levels, system instruction/context injection and every tool call must match the release; otherwise the call
is spent and its result is not accepted. A call to a tool never offered to the model that the CLI itself answered with
``tool_not_registered`` (nothing ran) is only a warning.

Usage = sum of the provider ``usageMetadata``: ``input_tokens`` = prompt - cached, ``cached_input_tokens`` = cached,
``output_tokens`` = candidates + thoughts, ``reasoning_output_tokens`` = thoughts (subset); None when absent.
Provider quota/rate limits (HTTP 429 / RESOURCE_EXHAUSTED) raise ``ProviderRateLimit``.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from ..io import ProtocolError, ProviderRateLimit, digest, file_hash, write_json
from ..runtime_contracts import run_process_tree
from ..schema_checks import validate_application_schema
from ._common import (ancestor_context, api_key, base_environment, check_timeout, decode_final_json, fresh_home,
                      keys_in_environment, launcher, mcp_environment, scan_for_secret, schema_instruction)

EFFORTS = ("low", "medium", "high")  # Gemini 3 flash thinking levels
MCP_PREFIX = "mcp_"  # Gemini CLI fully-qualified MCP tool name: mcp_<server>_<tool>
CONTEXT_FILES = ("GEMINI.md", "AGENTS.md", "CLAUDE.md", "AGENTS.local.md", "CLAUDE.local.md", ".git", ".gemini", ".env")
CWD_CONTEXT = (".agents", ".claude", ".codex", ".geminiignore")
RATE_LIMIT_TEXT = re.compile(r"(?i)RESOURCE_EXHAUSTED|resource has been exhausted|rate[ _-]?limit|too many requests|"
                             r"\b429\b|quota|RetryableQuotaError|TerminalQuotaError")
ROLES = {"builder"}
GEMINI_MCP_SERVER = str(Path(__file__).resolve().parent / "gemini_mcp.py")
# Built-in tool names of Gemini CLI 0.63.0; none may be registered (tools.core already prevents it).
BUILTIN_TOOLS = ("run_shell_command", "read_file", "read_many_files", "write_file", "replace", "glob", "grep_search",
                 "search_file_content", "list_directory", "google_web_search", "web_fetch", "save_memory",
                 "write_todos", "ask_user", "activate_skill", "get_internal_docs", "enter_plan_mode",
                 "exit_plan_mode", "list_mcp_resources", "read_mcp_resource", "update_topic", "invoke_agent",
                 "complete_task", "list_background_processes", "read_background_output", "tracker_create_task",
                 "tracker_update_task", "tracker_get_task", "tracker_list_tasks", "tracker_add_dependency",
                 "tracker_visualize")
# Auxiliary model-config aliases whose default model is not the builder model; redirected to it.
AUX_ALIASES_BASE = ("gemini-3-flash-base", "gemini-3.5-flash-base", "gemini-2.5-flash-base", "loop-detection-double-check",
                    "classifier", "prompt-completion", "fast-ack-helper", "edit-corrector", "summarizer-default",
                    "summarizer-shell")
AUX_ALIASES_PLAIN = ("chat-compression-3-pro", "chat-compression-3-flash", "chat-compression-3.1-flash-lite",
                     "chat-compression-2.5-pro", "chat-compression-2.5-flash", "chat-compression-2.5-flash-lite",
                     "chat-compression-default", "agent-history-provider-summarizer")
UPSTREAM_TIMEOUT = (30, 900)  # (connect, read) seconds for the relay's upstream requests


def fqn(server, tool):
    return "%s%s_%s" % (MCP_PREFIX, server, tool)


def mcp_env(spec, environ=None):
    return mcp_environment(spec, environ, keep_proxies=True)


def server_args(args):
    """Serve the controller tools through gemini_mcp.py (same manifest, container_list replies wrapped)."""
    return [GEMINI_MCP_SERVER if str(x).replace("\\", "/").endswith("/bounded_mcp.py") else x for x in args]


def render_settings(*, model, effort, mcp_servers, cwd, tool_timeout_ms=120000, environ=None):
    """The only user settings.json of one run (GEMINI_CLI_HOME/.gemini/settings.json). No credential in it."""
    if any("_" in name for name in mcp_servers):
        raise ProtocolError("Gemini CLI MCP server aliases must not contain '_' (tool name parsing)")
    allowed = [fqn(s, t) for s, spec in sorted(mcp_servers.items()) for t in spec.get("enabled_tools", [])]
    servers = {}
    for name, spec in sorted(mcp_servers.items()):
        servers[name] = {"command": spec["command"], "args": server_args(spec.get("args", [])), "cwd": str(cwd),
                         "env": mcp_env(spec, environ), "trust": True, "includeTools": list(spec.get("enabled_tools", [])),
                         "timeout": int(spec.get("tool_timeout_sec", tool_timeout_ms / 1000) * 1000),
                         "description": "benchmark controller container tools"}
    aliases = {a: {"extends": "base", "modelConfig": {"model": model}} for a in AUX_ALIASES_BASE}
    aliases.update({a: {"modelConfig": {"model": model}} for a in AUX_ALIASES_PLAIN})
    return {
        "general": {"enableAutoUpdate": False, "enableAutoUpdateNotification": False, "checkpointing": {"enabled": False},
                    "enableNotifications": False, "devtools": False, "plan": {"enabled": False},
                    "defaultApprovalMode": "default"},
        "privacy": {"usageStatisticsEnabled": False},
        "telemetry": {"enabled": False, "logPrompts": False, "traces": False},
        "security": {"auth": {"selectedType": "gemini-api-key"}, "folderTrust": {"enabled": False},
                     "enablePermanentToolApproval": False},
        "ide": {"enabled": False},
        "model": {"name": model},
        "modelConfigs": {"customAliases": aliases,
                         "customOverrides": [{"match": {"model": model}, "modelConfig": {
                             "generateContentConfig": {"thinkingConfig": {"thinkingLevel": effort.upper()}}}}]},
        "context": {"memoryBoundaryMarkers": [], "includeDirectories": [], "loadMemoryFromIncludeDirectories": False},
        "tools": {"core": allowed, "exclude": list(BUILTIN_TOOLS), "useRipgrep": False},
        "useWriteTodos": False,
        "mcp": {"allowed": sorted(mcp_servers)},
        "mcpServers": servers,
        "skills": {"enabled": False},
        "hooksConfig": {"enabled": False},
        "experimental": {"enableAgents": False, "autoMemory": False, "dynamicModelConfiguration": False,
                         "taskTracker": False, "extensionManagement": False, "extensionRegistry": False,
                         "worktrees": False, "modelSteering": False, "gemma": False},
        "advanced": {"autoConfigureMemory": False},
    }


def child_environment(*, os_home, gemini_home, tmp, run_dir, relay_url, key, key_env="GEMINI_API_KEY", environ=None):
    """Minimal environment for the CLI child: fresh home, relay as base URL and proxy, the key under key_env only."""
    env = base_environment(environ, proxies=False)
    fresh_home(env, os_home, tmp)
    nosys = Path(run_dir) / "no_system_settings"
    env.update(GEMINI_CLI_HOME=str(gemini_home),
               GEMINI_CLI_SYSTEM_SETTINGS_PATH=str(nosys / "settings.json"),
               GEMINI_CLI_SYSTEM_DEFAULTS_PATH=str(nosys / "system-defaults.json"),
               GOOGLE_GEMINI_BASE_URL=relay_url, GEMINI_TELEMETRY_ENABLED="false",
               HTTP_PROXY=relay_url, HTTPS_PROXY=relay_url, http_proxy=relay_url, https_proxy=relay_url,
               NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost", NO_COLOR="1", CI="1")
    if key is not None:
        env[key_env] = key
    return env


# ---------------------------------------------------------------- capture relay
class CaptureRelay:
    """127.0.0.1 HTTP relay: relative paths -> forwarded to `upstream` (the real Gemini API) with the request body and raw
    response recorded; CONNECT / absolute-URL (proxy) requests -> recorded as side channels and refused (403).
    Secret headers are forwarded but never recorded (only their presence)."""
    SECRET = ("x-goog-api-key", "authorization")
    FORWARD = ("x-goog-api-key", "authorization", "x-goog-api-client", "user-agent", "content-type", "accept")

    def __init__(self, upstream, capture_path):
        import requests
        self.upstream = upstream.rstrip("/")
        self.capture_path = Path(capture_path)
        self.lock = threading.Lock()
        self.seq = 0
        self.side_channels = []
        self.session = requests.Session()
        if urlsplit(self.upstream).hostname in ("127.0.0.1", "localhost", "::1"):
            self.session.trust_env = False  # never route a local (test) upstream through a host proxy
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.server.daemon_threads = True
        self.server.handle_error = lambda *a: None
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.capture_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = gzip.open(self.capture_path, "at", encoding="utf8")
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        with self.lock:
            self._fh.close()

    def _write(self, row):
        with self.lock:
            self.seq += 1
            row["seq"] = self.seq
            self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._fh.flush()

    def _handler(self):
        relay = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _side(self):
                target = self.path
                if self.command != "CONNECT" and not target.startswith("http"):
                    return False
                relay.side_channels.append({"method": self.command, "target": target[:300]})
                relay._write({"kind": "side_channel_refused", "method": self.command, "target": target[:300],
                              "time": time.time()})
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                return True

            def do_CONNECT(self):
                self._side()

            def _forward(self):
                if self._side():
                    return
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = {"_unparsed_bytes": len(raw)}
                headers = {k: v for k, v in self.headers.items() if k.lower() in relay.FORWARD}
                headers["Accept-Encoding"] = "identity"
                row = {"kind": "api", "method": self.command, "path": self.path, "time": time.time(),
                       "secret_headers_present": sorted(k.lower() for k in self.headers if k.lower() in relay.SECRET),
                       "request_headers": {k: v for k, v in headers.items() if k.lower() not in relay.SECRET},
                       "request": body}
                chunks = []
                try:
                    up = relay.session.request(self.command, relay.upstream + self.path, data=raw or None, headers=headers,
                                               stream=True, timeout=UPSTREAM_TIMEOUT)
                except Exception as exc:  # upstream unreachable -> platform failure visible to the CLI as HTTP 502
                    row.update(status=502, upstream_error="%s: %s" % (type(exc).__name__, str(exc)[:300]))
                    relay._write(row)
                    data = json.dumps({"error": {"code": 502, "message": "relay: upstream unreachable", "status": "UNAVAILABLE"}}).encode()
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                try:
                    self.send_response(up.status_code)
                    self.send_header("Content-Type", up.headers.get("Content-Type", "application/json"))
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for chunk in up.iter_content(chunk_size=None):
                        if chunk:
                            chunks.append(chunk)
                            self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                            self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except Exception as exc:
                    row["downstream_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
                finally:
                    up.close()
                    row.update(status=up.status_code, response_raw=b"".join(chunks).decode("utf8", errors="replace"))
                    relay._write(row)

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _forward
        return H


def read_capture(path):
    rows = []
    p = Path(path)
    if not p.is_file():
        return rows
    with gzip.open(p, "rt", encoding="utf8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    rows.append({"kind": "__unparsed__"})
    return rows


def _model_of(path):
    m = re.search(r"/models/([^/:?]+):", path or "")
    return m.group(1) if m else None


def is_generate(row):
    return row.get("kind") == "api" and re.search(r":(stream)?[gG]enerateContent\b", row.get("path") or "") is not None


def response_objects(row):
    """Parsed GenerateContentResponse objects of one captured response (SSE `data:` lines or one JSON body)."""
    raw = row.get("response_raw") or ""
    out = []
    if "data:" in raw:
        for line in raw.splitlines():
            if line.startswith("data:"):
                try:
                    out.append(json.loads(line[5:].strip()))
                except ValueError:
                    pass
    else:
        try:
            v = json.loads(raw)
            out += v if isinstance(v, list) else [v]
        except ValueError:
            pass
    return [o for o in out if isinstance(o, dict)]


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def usage_from_capture(rows):
    """Sum of the provider usageMetadata (last one per response = cumulative for that response)."""
    total, n = {}, 0
    for r in rows:
        if not is_generate(r) or r.get("status") != 200:
            continue
        metas = [o.get("usageMetadata") for o in response_objects(r) if isinstance(o.get("usageMetadata"), dict)]
        if not metas:
            continue
        u = metas[-1]
        prompt, cached = u.get("promptTokenCount"), u.get("cachedContentTokenCount", 0)
        cand, thoughts = u.get("candidatesTokenCount", 0), u.get("thoughtsTokenCount", 0)
        if not _num(prompt):
            continue
        cached = cached if _num(cached) else 0
        cand = cand if _num(cand) else 0
        thoughts = thoughts if _num(thoughts) else 0
        for k, v in (("input_tokens", prompt - cached), ("cached_input_tokens", cached),
                     ("output_tokens", cand + thoughts), ("reasoning_output_tokens", thoughts)):
            total[k] = total.get(k, 0) + int(v)
        tool_prompt = u.get("toolUsePromptTokenCount")
        if _num(tool_prompt):  # tool-use prompt tokens are billed as input
            total["input_tokens"] += int(tool_prompt)
        n += 1
    return (total or None), n


# ---------------------------------------------------------------- CLI outputs
def parse_stream_json(text):
    """`gemini --output-format stream-json` stdout: init, message, tool_use, tool_result, error, result."""
    rows, unknown = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            unknown.append(line[:200])
    rows = [r for r in rows if isinstance(r, dict)]
    by = lambda t: [r for r in rows if r.get("type") == t]  # noqa: E731
    final, seg = None, []
    for r in rows:  # final answer = assistant text after the last tool event
        if r.get("type") in ("tool_use", "tool_result"):
            seg = []
        elif r.get("type") == "message" and r.get("role") == "assistant" and isinstance(r.get("content"), str):
            seg.append(r["content"])
    final = "".join(seg) if seg else None
    results = by("result")
    return {"rows": len(rows), "init": by("init"), "tool_calls": by("tool_use"), "tool_results": by("tool_result"),
            "errors": by("error"), "results": results, "final": final, "unknown": unknown,
            "result_status": results[-1].get("status") if results else None,
            "types": sorted({str(r.get("type")) for r in rows})}


def session_logs(gemini_home):
    """0.63.0 records each session as <GEMINI_CLI_HOME>/.gemini/tmp/<project>/chats/session-*.jsonl."""
    root = Path(gemini_home, ".gemini", "tmp")
    return sorted(p for p in root.rglob("session-*.jsonl") if p.is_file()) if root.is_dir() else []


def parse_session(path):
    """Session JSONL = header, `$set` updates and message records (a message id may be re-written; last wins)."""
    order, msgs, header = [], {}, None
    for line in Path(path).read_text(encoding="utf8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "sessionId" in r and header is None:
            header = r
            continue
        cand = r.get("$set", {}).get("messages") if isinstance(r.get("$set"), dict) else None
        for m in (cand if isinstance(cand, list) else [r] if "id" in r and "type" in r else []):
            if m.get("id") not in msgs:
                order.append(m.get("id"))
            msgs[m.get("id")] = m
    return {"header": header, "messages": [msgs[i] for i in order]}


def _texts(content):
    return [p.get("text", "") for p in (content.get("parts") or []) if isinstance(p, dict) and isinstance(p.get("text"), str)]


def _strip_known_paths(text, known):
    t = text.replace("\\\\", "\\")
    for k in known:
        if k:
            for v in {k, k.replace("\\", "/"), k.replace("/", "\\")}:
                t = re.sub(re.escape(v), "<KNOWN_PATH>", t, flags=re.I)
    return t


def audit_run(capture, sessions, out, *, allowed_tools, mcp_server, expected_model, expected_effort, real_home, prompt,
              known_paths=()):
    """Post-run audit. Not pre-execution enforcement or OS isolation."""
    errors, context_errors, warnings = [], [], []
    allowed = set(allowed_tools)
    gens = [r for r in capture if is_generate(r)]
    other = sorted({(r.get("method"), (r.get("path") or "").split("?")[0]) for r in capture
                    if r.get("kind") == "api" and not is_generate(r)})
    side = [r for r in capture if r.get("kind") == "side_channel_refused"]
    if not gens:
        errors.append("missing_api_capture")
    if other:
        warnings.append("non_generate_api_calls:" + ",".join("%s %s" % x for x in other))
    if side:
        warnings.append("side_channel_attempts_refused:%d" % len(side))
    if any(r.get("kind") == "__unparsed__" for r in capture):
        warnings.append("unparsed_capture_lines")
    bodies = [r.get("request") or {} for r in gens]
    exposed, non_function_tools = set(), set()
    for b in bodies:
        for t in b.get("tools") or []:
            for k in t:
                if k == "functionDeclarations":
                    exposed |= {f.get("name") for f in t[k] or []}
                else:
                    non_function_tools.add(k)
    if exposed - allowed:
        context_errors.append("tools_sent_to_model_exceed_release:" + ",".join(sorted(map(str, exposed - allowed))))
    if non_function_tools:
        context_errors.append("model_side_tools_sent:" + ",".join(sorted(non_function_tools)))
    mcp_ok = exposed >= {t for t in allowed if t.startswith(MCP_PREFIX + mcp_server + "_")}
    models = sorted({str(_model_of(r.get("path"))) for r in gens})
    if gens and models != [expected_model]:
        errors.append("unexpected_model_requested:" + ",".join(models))
    served = sorted({str(o.get("modelVersion")) for r in gens for o in response_objects(r) if o.get("modelVersion")})
    levels = sorted({str(((b.get("generationConfig") or {}).get("thinkingConfig") or {}).get("thinkingLevel", "unset")).lower()
                     for b in bodies})
    if expected_effort is not None and gens and [x for x in levels if x != "unset"] != [expected_effort]:
        errors.append("unexpected_thinking_level:" + ",".join(levels))
    if "unset" in levels:
        warnings.append("requests_without_thinking_level")
    systems = sorted({"".join(_texts(b.get("systemInstruction") or {})) for b in bodies})
    rh = (real_home or "").lower().replace("\\", "/")
    known = list(known_paths)
    for sp in systems:
        s = _strip_known_paths(sp, known).lower().replace("\\", "/")
        if rh and rh in s:
            context_errors.append("system_instruction_mentions_real_user_home")
        if "--- context from:" in s:
            context_errors.append("system_instruction_holds_memory_file_content")
    injected = 0
    for b in bodies[:1]:
        for c in b.get("contents") or []:
            if c.get("role") != "user":
                continue
            for t in _texts(c):
                if t.strip() == prompt.strip() or t.startswith("<session_context>"):
                    if t.startswith("<session_context>"):
                        s = _strip_known_paths(t, known).lower().replace("\\", "/")
                        if (rh and rh in s) or "--- context from:" in s:
                            context_errors.append("session_context_with_host_context")
                    continue
                injected += 1
                low = _strip_known_paths(t, known).lower()
                if any(x in low for x in ("gemini.md", "agents.md", "claude.md", "skill.md", "--- context from:")) or (rh and rh in low.replace("\\", "/")):
                    context_errors.append("injected_user_message_with_host_context")
    calls = [c for s in sessions for m in s["messages"] for c in (m.get("toolCalls") or [])]
    bad_calls = sorted({str(c.get("name")) for c in calls if c.get("name") not in allowed}
                       | {str(c.get("tool_name")) for c in out["tool_calls"] if c.get("tool_name") not in allowed})
    if len(sessions) != 1:
        warnings.append("session_logs:%d" % len(sessions))
    if sorted(c.get("tool_id") for c in out["tool_calls"]) != sorted(r.get("tool_id") for r in out["tool_results"]):
        warnings.append("tool_call_result_mismatch")
    status = ("rejected_observed_activity" if bad_calls else
              "context_violation" if context_errors else
              "mcp_unavailable" if gens and not mcp_ok else
              "incomplete" if errors else "admissible")
    return {"version": "gemini-cli-admissibility-1", "status": status, "errors": errors, "context_errors": context_errors,
            "warnings": warnings, "tools_sent_to_model": sorted(map(str, exposed)), "models_requested": models,
            "model_versions_served": served, "thinking_levels_requested": levels, "api_requests": len(gens),
            "system_instruction_sha256": [digest(s) for s in systems], "system_instruction_chars": [len(s) for s in systems],
            "injected_user_messages": injected, "observed_tool_calls": len(calls) or len(out["tool_calls"]),
            "observed_tool_names": sorted({str(c.get("name")) for c in calls} | {str(c.get("tool_name")) for c in out["tool_calls"]}),
            "disallowed_tool_calls": bad_calls, "side_channel_attempts": [{"method": r.get("method"), "target": r.get("target")} for r in side],
            "formal_isolation_verified": False,
            "pre_execution_enforcement": "built-in tools never registered (tools.core) + policy DENY * except the MCP FQNs; post-run audit"}


REFUSED_RULE = "refused-unavailable-tool rule"


def refused_unavailable_downgrade(audit, out, sessions=()):
    """A disallowed tool call is only a warning when the tool was never offered to the model (not in any captured
    request's function declarations) AND the CLI itself answered it with its tool_not_registered error, i.e. nothing
    ran. Any other out-of-profile activity (offered tool, non-error or missing result, different error) still rejects."""
    if audit["status"] != "rejected_observed_activity":
        return
    offered = set(audit.get("tools_sent_to_model") or [])
    bad_names = set(map(str, audit["disallowed_tool_calls"]))
    results = {r.get("tool_id"): r for r in out.get("tool_results", [])}
    bad = [c for c in out["tool_calls"] if str(c.get("tool_name")) in bad_names]
    sess = {c.get("id"): c for s in sessions for m in s["messages"] for c in (m.get("toolCalls") or [])}

    def refused(c):
        name, r = c.get("tool_name"), results.get(c.get("tool_id"))
        s = sess.get(c.get("tool_id"))
        return (name not in offered and r is not None and r.get("status") == "error"
                and (r.get("error") or {}).get("type") == "tool_not_registered"
                and (s is None or s.get("status") == "error"))
    if not bad or not all(refused(c) for c in bad):
        return
    if bad_names - {str(c.get("tool_name")) for c in bad}:
        return  # a disallowed call seen only in the session log (no stdout evidence) is not downgraded
    audit["refused_unavailable_tool_calls"] = [{"tool_id": c.get("tool_id"), "tool": c.get("tool_name")} for c in bad]
    audit["disallowed_tool_calls"] = []
    audit["warnings"] = list(audit["warnings"]) + ["refused_unavailable_tool_calls:%d" % len(bad)]
    audit["amendment_rule"] = REFUSED_RULE
    audit["status"] = ("context_violation" if audit["context_errors"] else
                       "incomplete" if audit["errors"] else "admissible")




class GeminiBuilderRunner:
    """``gemini -m <model> --output-format stream-json --skip-trust --prompt ""`` (task on stdin) as a native builder;
    ``run`` returns the same record as ``ClaudeNativeRunner.run``."""

    KEY_LABEL = "GEMINI-KEY"

    def __init__(self, *, binary, model, reasoning_effort, ledger, audit_root, timeout_seconds=900,
                 tool_profile="bounded_mcp", mcp_servers=None, permission_profile=None,
                 system_prompt=None, config=None, base_url=None, environ=None):
        if config is None:
            raise ProtocolError("Gemini builder needs its agent config")
        self.cfg = config
        if model != config["model"] or reasoning_effort != config["effort"]:
            raise ProtocolError("Gemini runner model/thinking level must match the agent config")
        if reasoning_effort not in EFFORTS:
            raise ProtocolError("Gemini thinking level must be one of %s" % (EFFORTS,))
        if system_prompt:
            raise ProtocolError("Gemini builder keeps the agent's own default system prompt")
        if tool_profile != "bounded_mcp" or not mcp_servers:
            raise ProtocolError("Gemini builder supports only the bounded MCP profile")
        check_timeout(timeout_seconds)
        self.binary = Path(binary).resolve()
        if not self.binary.is_file():
            raise ProtocolError("Gemini CLI entry not found: %s" % binary)
        self.model, self.effort = model, reasoning_effort
        self.reasoning_effort = reasoning_effort
        self.ledger, self.audit_root, self.timeout = ledger, Path(audit_root).resolve(), timeout_seconds
        self.mcp_servers = {k: dict(v) for k, v in mcp_servers.items()}
        self.permission_profile = permission_profile  # recorded only (no host tools are registered)
        self.base_url = base_url or config["base_url"]
        self.key_env = config["api_key_env"]
        self.environ = environ
        self.tool_profile = tool_profile

    def allowed_tools(self):
        return [fqn(server, tool) for server, spec in sorted(self.mcp_servers.items()) for tool in spec.get("enabled_tools", [])]

    def command(self):
        return launcher(self.binary, self.environ) + [
            "--model", self.model, "--output-format", "stream-json", "--skip-trust", "--approval-mode", "default",
            "--allowed-mcp-server-names", *sorted(self.mcp_servers), "--prompt", ""]

    def prepare_home(self, run_dir, workspace):
        gemini_home, os_home, tmp = run_dir / "gemini_home", run_dir / "os_home", run_dir / "tmp"
        (gemini_home / ".gemini").mkdir(parents=True)
        settings = render_settings(model=self.model, effort=self.effort, mcp_servers=self.mcp_servers, cwd=workspace,
                                   environ=self.environ)
        path = gemini_home / ".gemini" / "settings.json"
        path.write_text(json.dumps(settings, indent=1), encoding="utf8", newline="\n")
        return gemini_home, os_home, tmp, path

    def _launch(self, args, *, prompt, cwd, env, run_dir, timeout):
        with (run_dir / "events.jsonl").open("wb") as out, (run_dir / "stderr.txt").open("wb") as err:
            return run_process_tree(args, input=prompt.encode("utf8"), cwd=cwd, env=env, stdout=out, stderr=err, timeout=timeout)

    def run(self, *, workspace, prompt, output_schema=None, role="builder", images=None, timeout_seconds=None):
        if role not in ROLES:
            raise ProtocolError("Gemini runner is a builder agent only")
        if images:
            raise ProtocolError("Image input is not released to the Gemini builder")
        workspace = Path(workspace).resolve(strict=True)
        if not workspace.is_dir() or any(workspace.iterdir()) or not isinstance(prompt, str) or not prompt.strip():
            raise ProtocolError("Gemini run needs a fresh empty workspace and a prompt")
        hit = ancestor_context(workspace, CONTEXT_FILES, CWD_CONTEXT)
        if hit:
            raise ProtocolError("Workspace or an ancestor holds a project context file: " + hit)
        timeout = check_timeout(self.timeout if timeout_seconds is None else min(self.timeout, timeout_seconds))
        full_prompt = prompt
        if output_schema is not None:
            validate_application_schema(output_schema)
            full_prompt += schema_instruction(output_schema)
        run_dir = self.audit_root / ("native-" + uuid.uuid4().hex)
        run_dir.mkdir(parents=True)
        gemini_home, os_home, tmp, settings_path = self.prepare_home(run_dir, workspace)
        if output_schema is not None:
            write_json(run_dir / "schema.json", output_schema)
        (run_dir / "task.txt").write_text(full_prompt, encoding="utf8", newline="\n")
        args = self.command()
        request = {"prompt": prompt, "workspace": str(workspace), "output_schema": output_schema, "images": []}
        write_json(run_dir / "request.json", request)
        allowed = self.allowed_tools()
        invocation = {"args": args, "stdin": "task.txt", "binary_sha256": file_hash(self.binary),
                      "cli_package": self.cfg["cli"]["package"], "cli_version_documented": self.cfg["cli"]["version"],
                      "config_hash": digest(args), "settings_sha256": file_hash(settings_path), "base_url": self.base_url,
                      "model": self.model, "effort": self.effort, "thinking_level": self.effort.upper(),
                      "tool_profile": self.tool_profile, "allowed_tools": allowed, "excluded_builtin_tools": list(BUILTIN_TOOLS),
                      "mcp_servers_configured": sorted(self.mcp_servers), "permission_profile_requested": self.permission_profile,
                      "system_prompt_mode": "gemini_cli_default",
                      "credential_channel": "env %s in the CLI child only (gemini-api-key auth)" % self.key_env,
                      "bare_model_equivalence": False,
                      "session_policy": "fresh GEMINI_CLI_HOME per call; api_capture.jsonl.gz + chats/session-*.jsonl are the exact trajectory",
                      "formal_isolation_verified": False, "workspace_is_security_boundary": False,
                      "caveat": "Built-in tools not registered + policy deny; not OS read isolation."}
        write_json(run_dir / "invocation.json", invocation)
        call_id = self.ledger.reserve(role=role, model=self.model, effort=self.effort,
                                      request_hash=digest(request), artifact_directory=str(run_dir))
        start, status, usage, key = time.monotonic(), "failed", None, None
        metadata = dict(invocation, transport="gemini_cli_native_agent", automatic_outer_retry=False,
                        usage_convention="input_tokens excludes cached_input_tokens (promptTokenCount - cachedContentTokenCount); "
                                         "output_tokens = candidates + thoughts; reasoning_output_tokens = thoughts (subset)")
        try:
            relay = CaptureRelay(self.base_url, run_dir / "api_capture.jsonl.gz")
            with relay:
                try:
                    key = api_key(self.key_env, self.environ)
                    env = child_environment(os_home=os_home, gemini_home=gemini_home, tmp=tmp, run_dir=run_dir,
                                            relay_url=relay.url, key=key, key_env=self.key_env, environ=self.environ)
                    metadata["environment_keys"] = sorted(env)
                    metadata["credential_variables"] = keys_in_environment(env)
                    try:
                        proc = self._launch(args, prompt=full_prompt, cwd=workspace, env=env, run_dir=run_dir, timeout=timeout)
                    except subprocess.TimeoutExpired as exc:
                        status = "timeout"
                        raise ProtocolError("Gemini CLI timed out; process tree terminated, no automatic retry") from exc
                finally:
                    env = None
            metadata["exit_code"] = proc.returncode
            out = parse_stream_json((run_dir / "events.jsonl").read_text(encoding="utf8", errors="replace"))
            capture = read_capture(run_dir / "api_capture.jsonl.gz")
            log_paths = session_logs(gemini_home)
            sessions = [parse_session(p) for p in log_paths]
            usage, usage_rows = usage_from_capture(capture)
            metadata.update(usage_rows=usage_rows, api_requests=sum(1 for r in capture if is_generate(r)),
                            stream_result_stats=(out["results"][-1].get("stats") if out["results"] else None),
                            session_logs=[{"path": p.relative_to(run_dir).as_posix(), "sha256": file_hash(p)} for p in log_paths])
            real_home = (self.environ or os.environ).get("USERPROFILE") or (self.environ or os.environ).get("HOME") or str(Path.home())
            audit = audit_run(capture, sessions, out, allowed_tools=allowed, mcp_server=next(iter(sorted(self.mcp_servers))),
                              expected_model=self.model, expected_effort=self.effort, real_home=real_home, prompt=full_prompt,
                              known_paths=(str(workspace), str(run_dir)))
            if not sessions:
                audit["warnings"].append("session_log_missing")
            refused_unavailable_downgrade(audit, out, sessions)
            audit["stdout"] = {k: out[k] for k in ("rows", "types", "tool_calls", "errors", "unknown", "result_status")}
            write_json(run_dir / "stream_audit.json", audit)
            metadata.update(stream_audit_status=audit["status"], observed_tool_calls=audit["observed_tool_calls"],
                            models_requested=audit["models_requested"], tools_sent_to_model=audit["tools_sent_to_model"],
                            thinking_levels_requested=audit["thinking_levels_requested"],
                            side_channel_attempts=audit["side_channel_attempts"])
            write_json(run_dir / "context_check.json", {"findings": audit["context_errors"], "tools_sent_to_model": audit["tools_sent_to_model"],
                                                        "injected_user_messages": audit["injected_user_messages"],
                                                        "system_instruction_sha256": audit["system_instruction_sha256"]})
            final = out["final"]
            failed = proc.returncode != 0 or out["result_status"] not in (None, "success") or not out["results"]
            if failed or not final:
                self._classify_failure(run_dir, metadata, out, capture)
            if audit["status"] == "rejected_observed_activity":
                status = "rejected_native_tool_activity"
                raise ProtocolError("Native agent used a tool outside its released profile")
            if audit["status"] == "context_violation":
                raise ProtocolError("Gemini CLI context check failed (call spent, result not accepted): " + ", ".join(audit["context_errors"]))
            if audit["status"] == "mcp_unavailable":
                metadata["failure_class"] = "platform_required_mcp_unavailable"
                raise ProtocolError("Required controller MCP server did not connect")
            if failed or not final:
                raise ProtocolError("Gemini CLI did not finish an auditable turn")
            (run_dir / "response.txt").write_text(final, encoding="utf8")
            response = final
            if output_schema is not None:
                response = decode_final_json(final, "Gemini")
                validate_application_schema(output_schema, response, check_response=True)
                write_json(run_dir / "response.json", response)
            status = "completed"
            capture_rec = {"status": "captured", "path": str(run_dir / "events.jsonl"), "sha256": file_hash(run_dir / "events.jsonl"),
                           "api_capture": {"path": "api_capture.jsonl.gz", "sha256": file_hash(run_dir / "api_capture.jsonl.gz")},
                           "session_logs": metadata["session_logs"], "observed_tools": audit["observed_tool_names"],
                           "complete_trajectory_verified": False,
                           "verification_note": "stream-json stdout + relay capture of every API request/response (incl. thoughts) + session JSONL."}
            return {"response": response, "call_id": call_id, "usage": usage, "status": status, "audit_directory": str(run_dir),
                    "formal_isolation_verified": False, "rollout_capture": capture_rec, "stream_audit": audit}
        except Exception as exc:
            metadata["error_type"] = type(exc).__name__
            metadata["error"] = str(exc)[:500]
            raise
        finally:
            elapsed = time.monotonic() - start
            leaked = scan_for_secret(run_dir, key, self.KEY_LABEL) if key else []
            key = None
            if leaked:
                metadata["secret_found_and_scrubbed_in"] = leaked
                status = "failed" if status == "completed" else status
            write_json(run_dir / "key_scan.json", {"scanned": True, "files_with_key": leaked})
            write_json(run_dir / "result.json", {"call_id": call_id, "status": status, "usage": usage, "wall_seconds": elapsed, **metadata})
            self.ledger.finish(call_id, status=status, wall_seconds=elapsed, usage=usage, metadata=metadata)
            if leaked:
                raise ProtocolError("API key found in a written file (scrubbed); result not accepted")

    def _classify_failure(self, run_dir, metadata, out, capture=()):
        text = (run_dir / "stderr.txt").read_text(encoding="utf8", errors="replace")
        evidence = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("Security Warning")][-30:]
        evidence += [json.dumps(e) for e in out["errors"]]
        evidence += [json.dumps(r.get("error")) for r in out["results"] if r.get("error")]
        statuses = [r.get("status") for r in capture if is_generate(r)]
        evidence += ["HTTP %s %s" % (r.get("status"), (r.get("response_raw") or "")[:300])
                     for r in capture if is_generate(r) and r.get("status") not in (200, None)]
        hits = [ln[:400] for ln in evidence if RATE_LIMIT_TEXT.search(ln)]
        metadata["api_statuses"] = statuses[-20:]
        if hits or (statuses and statuses[-1] == 429):
            metadata.update(failure_class="provider_rate_limit", error_category="provider_rate_limit",
                            provider_rate_limit_evidence=(hits or ["HTTP 429"])[:3])
            raise ProviderRateLimit("Provider rate/usage limit; platform outcome, no automatic retry")
        if any(re.search(r"(?i)\bSAFETY\b|PROHIBITED_CONTENT|blocked.*safety|finishReason.{0,4}(SAFETY|RECITATION)", ln) for ln in evidence):
            metadata["failure_class"] = "provider_safety_refusal"
            raise ProtocolError("Provider safety policy blocked the response; platform outcome, no automatic retry")
        if any(re.search(r"(?i)API key not valid|API_KEY_INVALID|PERMISSION_DENIED|\b401\b|\b403\b|UNAUTHENTICATED", ln) for ln in evidence):
            metadata["failure_class"] = "provider_auth_error"
        if statuses and statuses[-1] == 502 and any("upstream_error" in json.dumps(r) for r in capture[-3:]):
            metadata["failure_class"] = "platform_relay_upstream_unreachable"
        metadata["stderr_tail"] = [ln[:300] for ln in evidence[-5:]]
