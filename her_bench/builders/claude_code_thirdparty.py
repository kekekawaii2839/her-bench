"""Claude Code driving a non-Anthropic model (the ``cc-*`` builders).

The agent side is the same as the Claude Code builder (``claude_code.ClaudeCodeBuilderRunner``): Claude Code's
default system prompt, ``--tools ""`` + only the controller MCP container tools, ``--setting-sources ""``, no slash
commands, no session persistence, stream-json transcript = exact trajectory, post-run stream audit with the
refused-unavailable-tool rule. What differs is only the model endpoint:

* a per-run relay on ``127.0.0.1:<random>`` is ``ANTHROPIC_BASE_URL``. It forwards only ``POST /v1/messages`` (and
  ``/count_tokens``) to the configured upstream, drops the dummy credential Claude Code sends and injects the real
  upstream credential (the key is never in the Claude Code environment, argv, a file, the ledger or a capture). Every
  request/response is recorded in ``api_capture.jsonl.gz`` with secret headers redacted (presence only). The relay is
  also the CLI's HTTP(S) proxy: any other destination is recorded and refused (403); a request for another model is
  refused (400).
* upstreams: DeepSeek and Moonshot through their Anthropic-compatible endpoints (key ``DEEPSEEK_API_KEY`` /
  ``MOONSHOT_API_KEY``); Gemini through a per-run LiteLLM gateway (key ``GEMINI_API_KEY``), with Gemini thought
  signatures recorded from each response and re-attached to the replayed tool_use blocks of the next request, and
  one retry of a response ending in ``MALFORMED_FUNCTION_CALL``; GPT models through the same LiteLLM gateway to the
  OpenAI API (key ``OPENAI_API_KEY``).
* Claude Code environment: ``ANTHROPIC_BASE_URL=<relay>``, ``ANTHROPIC_AUTH_TOKEN=<dummy>`` (no API key), fresh
  ``CLAUDE_CONFIG_DIR`` and home per run, every model alias = the builder model, telemetry/non-essential traffic,
  memory, CLAUDE.md, bundled skills and fallbacks off.
* effort: Claude Code sends ``output_config.effort`` for a non-Claude model id; the relay enforces the configured
  value (rewrites and records any other value) and the audit requires every forwarded request to carry it.
* model id: Claude Code strips a ``[1m]`` suffix before sending (it only switches its own context window).

Post-run audit (call spent, result not accepted on failure): upstream model == expected, effort == expected, tools
offered within the release, no side channel or refused request, the dummy credential on every request, no login
credentials used, key absent from every file of the run directory. Usage is summed from the captured upstream
responses (provider-side usage when a gateway is used).

The GPT path (``cc-gpt61sol``, ``cc-luna``) goes through LiteLLM to the OpenAI API with ``OPENAI_API_KEY``; this
differs from the endpoint used for the corresponding paper runs and its results are not directly comparable.
"""
from __future__ import annotations

import contextlib
import gzip
import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from ..io import ProtocolError, ProviderRateLimit, write_json
from ._common import api_key, base_environment, fresh_home
from .claude_code import ClaudeCodeBuilderRunner, login_check

DUMMY_TOKEN = "dummy-not-a-key"
EFFORT_VALUES = ("low", "medium", "high", "xhigh", "max")
CLI_SWITCHES = (
    "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK", "CLAUDE_CODE_NO_MODEL_FALLBACK", "CLAUDE_CODE_DISABLE_ADVISOR_TOOL",
    "CLAUDE_CODE_DISABLE_ADVISOR_TOOLS", "CLAUDE_CODE_DISABLE_ATTACHMENTS", "CLAUDE_CODE_DISABLE_AUTO_MEMORY",
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS", "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
    "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS", "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS", "CLAUDE_CODE_DISABLE_CLAUDE_API_SKILL",
    "CLAUDE_CODE_DISABLE_CLAUDE_CODE_SKILL", "CLAUDE_CODE_DISABLE_POLICY_SKILLS", "CLAUDE_CODE_DISABLE_ORG_MEMORY",
    "CLAUDE_CODE_DISABLE_FILE_CHECKPOINTING", "CLAUDE_CODE_DISABLE_WORKFLOWS", "CLAUDE_CODE_DISABLE_CRON",
    "DISABLE_TELEMETRY", "DISABLE_ERROR_REPORTING", "DISABLE_AUTOUPDATER", "DISABLE_BUG_COMMAND",
    "DISABLE_COST_WARNINGS", "DISABLE_NON_ESSENTIAL_MODEL_CALLS", "CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY",
    "CLAUDE_CODE_DISABLE_TERMINAL_TITLE", "CLAUDE_CODE_HIDE_CWD")
# CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS is not set: it would drop output_config.effort.
MODEL_ALIAS_ENV = ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
                   "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_DEFAULT_FABLE_MODEL", "ANTHROPIC_SMALL_FAST_MODEL",
                   "CLAUDE_CODE_SUBAGENT_MODEL")
CLI_ENV_EXTRA_ALLOWED = re.compile(r"CLAUDE_CODE_AUTO_COMPACT_WINDOW|CLAUDE_CODE_MAX_OUTPUT_TOKENS")
SECRET_HEADERS = ("authorization", "x-api-key", "x-goog-api-key", "proxy-authorization", "chatgpt-account-id")
DROP_HEADERS = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding", "keep-alive",
                "proxy-connection", "te", "upgrade"} | set(SECRET_HEADERS)
FORWARD_PATHS = re.compile(r"^/v1/messages(/count_tokens)?/?$")
UPSTREAM_TIMEOUT = (30, 1800)
RATE_LIMIT_TEXT = re.compile(r"(?i)\b429\b|rate[ _-]?limit|too many requests|quota|overloaded|RESOURCE_EXHAUSTED|insufficient balance")


def strip_1m(model):
    return re.sub(r"\[1m\]$", "", model or "")


def validate_thirdparty_config(cfg):
    for key in ("cli_model", "upstream_model", "upstream", "auth_header", "effort_policy"):
        if not cfg.get(key):
            raise ProtocolError("Claude Code third-party config missing " + key)
    if cfg["auth_header"] not in ("authorization_bearer", "x-api-key"):
        raise ProtocolError("auth_header must be authorization_bearer or x-api-key")
    if strip_1m(cfg["cli_model"]) != cfg["upstream_model"] or cfg["model"] != cfg["upstream_model"]:
        raise ProtocolError("cli_model minus [1m] must equal upstream_model and model")
    for k in (cfg.get("cli_env_extra") or {}):
        if not CLI_ENV_EXTRA_ALLOWED.fullmatch(k):
            raise ProtocolError("cli_env_extra key not allowed: " + k)
    gw = cfg.get("gateway")
    if gw:
        from .litellm_gateway import check_gateway_config
        check_gateway_config(gw)
        if gw["provider_key_env"] != cfg["api_key_env"]:
            raise ProtocolError("gateway provider_key_env must equal api_key_env")
    elif not cfg["upstream"].startswith("https://"):
        raise ProtocolError("direct upstream must be an https URL")
    return cfg


def auth_headers(kind, key):
    return {"Authorization": "Bearer " + key} if kind == "authorization_bearer" else {"x-api-key": key}


# ---------------------------------------------------------------- relay
def _sse_tool_signatures(raw):
    """{tool_use_id: signature} from a relayed Anthropic response (SSE or JSON). LiteLLM puts Gemini's real thought
    signature on tool_use blocks as provider_specific_fields.signature."""
    out = {}
    def take(block):
        if isinstance(block, dict) and block.get("type") == "tool_use":
            sig = (block.get("provider_specific_fields") or {}).get("signature")
            if isinstance(block.get("id"), str) and isinstance(sig, str) and sig:
                out[block["id"]] = sig
    try:
        obj = json.loads(raw)
        for b in (obj.get("content") or []) if isinstance(obj, dict) else []:
            take(b)
        return out
    except ValueError:
        pass
    for line in raw.splitlines():
        if line.startswith("data:"):
            try:
                ev = json.loads(line[5:].strip())
            except ValueError:
                continue
            if isinstance(ev, dict) and ev.get("type") == "content_block_start":
                take(ev.get("content_block"))
    return out


def _restore_tool_signatures(body, sigs):
    """Re-attach recorded signatures to replayed tool_use blocks that Claude Code stripped. Returns (body, restored,
    missing): missing = replayed tool_use ids with no signature on record (LiteLLM then falls back to its dummy)."""
    restored, missing = 0, 0
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return body, 0, 0
    new_msgs = []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), list):
            content = []
            for c in m["content"]:
                if isinstance(c, dict) and c.get("type") == "tool_use":
                    have = (c.get("provider_specific_fields") or {}).get("signature")
                    if not have:
                        sig = sigs.get(c.get("id"))
                        if sig:
                            c = dict(c, provider_specific_fields=dict(c.get("provider_specific_fields") or {}, signature=sig))
                            restored += 1
                        else:
                            missing += 1
                content.append(c)
            m = dict(m, content=content)
        new_msgs.append(m)
    return dict(body, messages=new_msgs), restored, missing


class AnthropicRelay:
    """127.0.0.1 relay: Claude Code -> (this) -> upstream Anthropic-format endpoint.
    * relative POST /v1/messages[/count_tokens] (query kept) -> forwarded to <upstream>/v1/messages..., dummy auth
      dropped, real key injected; request/response recorded (secrets: presence only);
    * request.model != expected upstream model -> 400 refused (recorded);
    * effort: policy "enforce" -> output_config.effort set to the configured value if different/missing (recorded);
    * any other path -> 404 refused (recorded); CONNECT / absolute-URL proxy requests -> 403 side channel (recorded).
    """

    def __init__(self, *, upstream, capture_path, key, auth_header, expected_model, effort, effort_policy="enforce",
                 extra_headers=None, restore_signatures=False):
        import requests
        self.restore_signatures = restore_signatures  # Gemini through LiteLLM only (see _restore_tool_signatures)
        self.tool_signatures = {}
        self.upstream = upstream.rstrip("/")
        self.capture_path = Path(capture_path)
        self._key, self.auth_header = key, auth_header
        self.expected_model, self.effort, self.effort_policy = expected_model, effort, effort_policy
        self.extra_headers = dict(extra_headers or {})
        self.lock = threading.Lock()
        self.seq = 0
        self.side_channels, self.refused = [], []
        self.session = requests.Session()
        self.session.trust_env = False  # the relay itself goes straight to the configured upstream only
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
        self._key = None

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

            def _reply(self, code, obj, close=True):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            def _side(self):
                if self.command != "CONNECT" and not self.path.startswith("http"):
                    return False
                rec = {"method": self.command, "target": self.path[:300]}
                relay.side_channels.append(rec)
                relay._write(dict(rec, kind="side_channel_refused", time=time.time()))
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                return True

            def do_CONNECT(self):
                self._side()

            def _refuse(self, why, body=None, code=404):
                rec = {"method": self.command, "path": self.path[:300], "reason": why}
                relay.refused.append(rec)
                relay._write(dict(rec, kind="refused", time=time.time(),
                                  request_model=(body or {}).get("model") if isinstance(body, dict) else None))
                self._reply(code, {"type": "error", "error": {"type": "invalid_request_error" if code == 400 else "not_found_error",
                                                              "message": "relay: " + why}})

            def _forward(self):
                if self._side():
                    return
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = None
                parts = urlsplit(self.path)
                if self.command != "POST" or not FORWARD_PATHS.match(parts.path):
                    return self._refuse("path not released")
                if not isinstance(body, dict):
                    return self._refuse("body is not a JSON object", code=400)
                if body.get("model") != relay.expected_model:
                    return self._refuse("model %r is not the released model" % body.get("model"), body, code=400)
                sent_effort = (body.get("output_config") or {}).get("effort") if isinstance(body.get("output_config"), dict) else None
                rewritten = None
                if parts.path.rstrip("/") == "/v1/messages" and relay.effort_policy == "enforce" and sent_effort != relay.effort:
                    oc = dict(body.get("output_config") or {}) if isinstance(body.get("output_config"), dict) else {}
                    oc["effort"] = relay.effort
                    body = dict(body, output_config=oc)
                    rewritten = {"from": sent_effort, "to": relay.effort}
                    raw = json.dumps(body).encode()
                sig_restore = None
                if relay.restore_signatures and parts.path.rstrip("/") == "/v1/messages":
                    with relay.lock:
                        known = dict(relay.tool_signatures)
                    body, n_rest, n_miss = _restore_tool_signatures(body, known)
                    sig_restore = {"restored": n_rest, "missing": n_miss}
                    if n_rest:
                        raw = json.dumps(body).encode()
                headers = {k: v for k, v in self.headers.items() if k.lower() not in DROP_HEADERS}
                headers["Accept-Encoding"] = "identity"
                headers["Content-Type"] = "application/json"
                headers.update(relay.extra_headers)
                row = {"kind": "api", "method": "POST", "path": self.path, "time": time.time(),
                       "client_secret_headers_present": sorted(k.lower() for k in self.headers if k.lower() in SECRET_HEADERS),
                       "client_auth_is_dummy": DUMMY_TOKEN in (self.headers.get("authorization") or "") + (self.headers.get("x-api-key") or ""),
                       "forwarded_headers": sorted(headers), "injected_auth": relay.auth_header,
                       "effort_sent_by_cli": sent_effort, "effort_rewritten": rewritten, "signature_restore": sig_restore,
                       "request": body}
                headers.update(auth_headers(relay.auth_header, relay._key))
                chunks = []
                try:
                    up = relay.session.post(relay.upstream + self.path, data=raw, headers=headers, stream=True,
                                            timeout=UPSTREAM_TIMEOUT)
                except Exception as exc:
                    row.update(status=502, upstream_error="%s: %s" % (type(exc).__name__, str(exc)[:300]))
                    relay._write(row)
                    self._reply(502, {"type": "error", "error": {"type": "api_error", "message": "relay: upstream unreachable"}})
                    return
                try:
                    self.send_response(up.status_code)
                    self.send_header("Content-Type", up.headers.get("Content-Type", "application/json"))
                    for h in ("request-id", "x-request-id", "retry-after"):
                        if up.headers.get(h):
                            self.send_header(h, up.headers[h])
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
                    row.update(status=up.status_code, response_headers={k: v for k, v in up.headers.items()
                                                                        if k.lower() not in SECRET_HEADERS and k.lower() != "set-cookie"},
                               response_raw=b"".join(chunks).decode("utf8", errors="replace"))
                    if relay.restore_signatures and up.status_code == 200:
                        got = _sse_tool_signatures(row["response_raw"])
                        if got:
                            with relay.lock:
                                relay.tool_signatures.update(got)
                        row["signatures_recorded"] = len(got)
                    relay._write(row)

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _forward
        return H


# ---------------------------------------------------------------- capture analysis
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


def is_messages(row):
    return row.get("kind") == "api" and urlsplit(row.get("path") or "").path.rstrip("/") == "/v1/messages"


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def response_usage(row):
    """Anthropic usage of one captured response: SSE message_start.message.usage overlaid by message_delta.usage
    (cumulative), or the JSON body's usage."""
    raw = row.get("response_raw") or ""
    usage = {}
    if "data:" in raw:
        for line in raw.splitlines():
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except ValueError:
                continue
            u = None
            if ev.get("type") == "message_start":
                u = (ev.get("message") or {}).get("usage")
            elif ev.get("type") == "message_delta":
                u = ev.get("usage")
            for k, v in (u or {}).items():
                if _num(v):
                    usage[k] = v
    else:
        try:
            usage = {k: v for k, v in (json.loads(raw).get("usage") or {}).items() if _num(v)}
        except (ValueError, AttributeError):
            usage = {}
    return usage


def usage_from_capture(rows):
    """Sum over 200 /v1/messages responses. Anthropic convention (DeepSeek/Moonshot follow it): input_tokens excludes
    cache read and cache write; output_tokens includes thinking."""
    total, n = {}, 0
    for r in rows:
        if not is_messages(r) or r.get("status") != 200:
            continue
        u = response_usage(r)
        if not u:
            continue
        for src, dst in (("input_tokens", "input_tokens"), ("cache_read_input_tokens", "cached_input_tokens"),
                         ("cache_creation_input_tokens", "cache_write_input_tokens"), ("output_tokens", "output_tokens")):
            if _num(u.get(src)):
                total[dst] = total.get(dst, 0) + int(u[src])
        n += 1
    return (total or None), n


def tools_offered(rows):
    names = set()
    for r in rows:
        if r.get("kind") == "api" and isinstance(r.get("request"), dict):
            for t in r["request"].get("tools") or []:
                if isinstance(t, dict):
                    names.add(str(t.get("name")))
    return sorted(names)


def audit_capture(rows, *, expected_model, expected_effort, allowed_tools, require_effort=True):
    errors, warnings = [], []
    api = [r for r in rows if r.get("kind") == "api"]
    msgs = [r for r in api if is_messages(r)]
    if not msgs:
        errors.append("no_messages_request_captured")
    models = sorted({str((r.get("request") or {}).get("model")) for r in api})
    if any(m != expected_model for m in models):
        errors.append("unexpected_model_forwarded:" + ",".join(m for m in models if m != expected_model))
    efforts = sorted({str(((r.get("request") or {}).get("output_config") or {}).get("effort")) for r in msgs})
    if require_effort and efforts and efforts != [expected_effort]:
        errors.append("unexpected_effort_forwarded:" + ",".join(efforts))
    rewrites = [r.get("effort_rewritten") for r in msgs if r.get("effort_rewritten")]
    if rewrites:
        warnings.append("relay_rewrote_effort:%d" % len(rewrites))
    thinking = sorted({json.dumps((r.get("request") or {}).get("thinking"), sort_keys=True) for r in msgs})
    offered = tools_offered(rows)
    extra = sorted(set(offered) - set(allowed_tools))
    if extra:
        errors.append("tools_offered_exceed_release:" + ",".join(extra))
    side = [r for r in rows if r.get("kind") == "side_channel_refused"]
    if side:
        errors.append("side_channel_attempts:%d" % len(side))
    refused = [r for r in rows if r.get("kind") == "refused"]
    if refused:
        errors.append("relay_refused_requests:%d" % len(refused))
    if any(not r.get("client_auth_is_dummy") for r in api):
        errors.append("cli_sent_non_dummy_credential")
    if any(r.get("kind") == "__unparsed__" for r in rows):
        errors.append("capture_unparsed_rows")
    uids = set()
    for r in msgs:
        md = (r.get("request") or {}).get("metadata") or {}
        try:
            uid = json.loads(md.get("user_id") or "{}")
        except (ValueError, TypeError):
            uid = {}
        if uid.get("account_uuid"):
            errors.append("cli_request_carries_account_uuid")
            break
        uids.add(uid.get("device_id"))
    statuses = [r.get("status") for r in msgs]
    return {"version": "cc-thirdparty-relay-audit-1", "errors": errors, "warnings": warnings,
            "api_requests": len(api), "messages_requests": len(msgs), "models_forwarded": models,
            "efforts_forwarded": efforts, "efforts_sent_by_cli": sorted({str(r.get("effort_sent_by_cli")) for r in msgs}),
            "effort_rewrites": rewrites, "thinking_params": [json.loads(t) for t in thinking], "tools_offered": offered,
            "side_channels": [{"method": r.get("method"), "target": r.get("target")} for r in side],
            "refused": [{"path": r.get("path"), "reason": r.get("reason")} for r in refused],
            "upstream_statuses": statuses[-30:], "device_ids": sorted(x for x in uids if x)}




# ---------------------------------------------------------------- runner
class ThirdPartyClaudeCodeRunner(ClaudeCodeBuilderRunner):
    """Claude Code (default system prompt, controller MCP tools only) on a third-party model via the per-run relay;
    ``run`` returns the same record as ``ClaudeNativeRunner.run``."""

    TRANSPORT = "claude_code_thirdparty_relay"
    KEY_LABEL = "PROVIDER-KEY"

    def __init__(self, *, binary, model, reasoning_effort, ledger, audit_root, timeout_seconds=900,
                 tool_profile="bounded_mcp", mcp_servers=None, permission_profile=None,
                 system_prompt=None, config=None, environ=None, upstream=None,
                 gateway_upstream=None):
        if config is None:
            raise ProtocolError("Claude Code third-party builder needs its agent config")
        validate_thirdparty_config(config)
        super().__init__(binary=binary, model=model, reasoning_effort=reasoning_effort, ledger=ledger,
                         audit_root=audit_root, timeout_seconds=timeout_seconds, tool_profile=tool_profile,
                         mcp_servers=mcp_servers, permission_profile=permission_profile,
                         system_prompt=system_prompt, config=config, environ=environ)
        self.upstream = upstream or config["upstream"]
        self.gateway_upstream = gateway_upstream  # optional provider endpoint behind the gateway (local tests)

    @staticmethod
    def _check_model(cfg, model, effort):
        if model != cfg["cli_model"] or effort != cfg["effort"]:
            raise ProtocolError("Third-party runner model/effort must match the agent config")

    def _model_for_ledger(self):
        return self.cfg["upstream_model"]

    def _invocation_extra(self):
        cfg = self.cfg
        return {"cli_package": cfg["cli"]["package"], "cli_version_documented": cfg["cli"]["version"],
                "system_prompt_mode": "claude_code_default", "provider": cfg["provider"], "cli_model": cfg["cli_model"],
                "upstream_model": cfg["upstream_model"], "effort_policy": cfg["effort_policy"], "upstream": self.upstream,
                "gateway": (cfg.get("gateway") or {}).get("kind"),
                "gateway_provider": (cfg.get("gateway") or {}).get("provider"),
                "credential_channel": "relay injects %s from env %s; the CLI gets a dummy token" % (cfg["auth_header"], cfg["api_key_env"])}

    def cli_environment(self, run_dir, relay_url):
        """Minimal env for Claude Code: fresh config dir/home, relay base URL + proxy, dummy token, model aliases,
        switches. No inherited CLAUDE*/ANTHROPIC*/provider variable, no real key."""
        env = base_environment(self.environ, proxies=False)
        fresh_home(env, Path(run_dir) / "cc_home", Path(run_dir) / "tmp")
        cfg_dir = Path(run_dir) / "cc_config"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        env.update(CLAUDE_CONFIG_DIR=str(cfg_dir), ANTHROPIC_BASE_URL=relay_url, ANTHROPIC_AUTH_TOKEN=DUMMY_TOKEN,
                   HTTP_PROXY=relay_url, HTTPS_PROXY=relay_url, http_proxy=relay_url, https_proxy=relay_url,
                   NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost", NO_COLOR="1")
        env.update({k: "1" for k in CLI_SWITCHES})
        env.update({k: self.cfg["cli_model"] for k in MODEL_ALIAS_ENV})
        for k, v in (self.cfg.get("cli_env_extra") or {}).items():
            env[k] = str(v)
        return env, cfg_dir

    @contextlib.contextmanager
    def _session(self, run_dir, state, metadata):
        cfg = self.cfg
        gwcfg = cfg.get("gateway") or {}
        key = api_key(cfg["api_key_env"], self.environ)
        state["secrets"] = [key]
        upstream, relay_key, relay_auth = self.upstream, key, cfg["auth_header"]
        gateway = None
        if gwcfg:
            from .litellm_gateway import LiteLLMGateway
            gateway = LiteLLMGateway(gwcfg, run_dir=run_dir, provider_key=key, model_alias=cfg["upstream_model"],
                                     provider_upstream=self.gateway_upstream, environ=self.environ)
            state["gateway"] = gateway
            state["secrets"].append(gateway.master_key)
            state.setdefault("cleanup", []).append(gateway.stop)
            gateway.start()
            upstream, relay_key, relay_auth = gateway.url, gateway.master_key, "authorization_bearer"
        relay = AnthropicRelay(upstream=upstream, capture_path=Path(run_dir) / "api_capture.jsonl.gz", key=relay_key,
                               auth_header=relay_auth, expected_model=cfg["upstream_model"], effort=cfg["effort"],
                               effort_policy=cfg["effort_policy"],
                               restore_signatures=bool(gwcfg) and gwcfg.get("restore_thought_signatures", False))
        state["relay"] = relay
        key = relay_key = None
        try:
            with relay:
                env, config_dir = self.cli_environment(run_dir, relay.url)
                state["config_dir"] = config_dir
                yield env
        finally:
            if gateway is not None:
                gateway.stop()

    def _post_run(self, run_dir, parsed, allowed, metadata, state):
        cfg = self.cfg
        capture = read_capture(Path(run_dir) / "api_capture.jsonl.gz")
        state["capture"] = capture
        usage, usage_rows = usage_from_capture(capture)
        relay_audit = audit_capture(capture, expected_model=cfg["upstream_model"], expected_effort=cfg["effort"],
                                    allowed_tools=allowed, require_effort=cfg["effort_policy"] != "none")
        login = login_check(parsed, state["config_dir"])
        relay_audit["errors"] += login["errors"]
        relay = state["relay"]
        if relay.restore_signatures:
            sr = [r.get("signature_restore") for r in capture if r.get("kind") == "api" and r.get("signature_restore")]
            relay_audit["signature_restore"] = {"restored": sum(x["restored"] for x in sr),
                                                "missing": sum(x["missing"] for x in sr),
                                                "recorded": sum(r.get("signatures_recorded") or 0 for r in capture)}
            if relay_audit["signature_restore"]["missing"]:
                relay_audit["warnings"].append("tool_use_signature_missing:%d" % relay_audit["signature_restore"]["missing"])
        gateway = state.get("gateway")
        if gateway is not None:
            gw_audit = gateway.audit(allowed_tools=allowed, expected_effort=cfg["effort"])
            relay_audit["gateway"] = gw_audit
            relay_audit["errors"] += ["gateway:" + e for e in gw_audit["errors"]]
            relay_audit["warnings"] += ["gateway:" + w for w in gw_audit["warnings"]]
            if gw_audit.get("provider_usage"):
                metadata["anthropic_side_usage"] = usage
                usage = gw_audit["provider_usage"]
                metadata["usage_convention"] = gw_audit["provider_usage_convention"]
        else:
            metadata["usage_convention"] = ("Anthropic: input_tokens excludes cache read/write; cached_input_tokens = "
                                            "cache_read; cache_write_input_tokens = cache_creation; output includes thinking")

        write_json(Path(run_dir) / "relay_audit.json", relay_audit)
        metadata.update(relay_audit_errors=relay_audit["errors"], relay_audit_warnings=relay_audit["warnings"],
                        api_key_source=login["apiKeySource"], usage_rows=usage_rows,
                        models_forwarded=relay_audit["models_forwarded"], efforts_forwarded=relay_audit["efforts_forwarded"],
                        efforts_sent_by_cli=relay_audit["efforts_sent_by_cli"], tools_offered=relay_audit["tools_offered"],
                        upstream_statuses=relay_audit["upstream_statuses"])
        state["capture_extra"] = {"api_capture": {"path": "api_capture.jsonl.gz"},
                                  "verification_note": "Exact stream-json transcript + relay capture of every upstream request/response."}
        return relay_audit["errors"], usage

    def _classify_failure(self, run_dir, metadata, parsed, result, state):
        capture = state.get("capture") or []
        bad = [r for r in capture if is_messages(r) and r.get("status") not in (200, None)]
        metadata["upstream_error_statuses"] = [r.get("status") for r in bad][-20:]
        if not bad and result.get("api_error_status") != 429:
            return
        last = bad[-1] if bad else {}
        text = (last.get("response_raw") or "")[:400]
        if result.get("api_error_status") == 429 or last.get("status") == 429 or \
                (bad and RATE_LIMIT_TEXT.search(text) and (result.get("is_error") or result.get("subtype") != "success")):
            if result.get("is_error") or result.get("subtype") != "success" or not isinstance(result.get("result"), str):
                metadata.update(failure_class="provider_rate_limit", error_category="provider_rate_limit",
                                provider_message=text[:200])
                raise ProviderRateLimit("Provider rate/usage limit (HTTP %s); platform outcome, no automatic retry" % last.get("status", 429))
        if last.get("status") in (401, 403):
            metadata["failure_class"] = "provider_auth_error"
        if last.get("status") == 402:
            metadata["failure_class"] = "provider_insufficient_balance"
        if last.get("status") == 502 and last.get("upstream_error"):
            metadata["failure_class"] = "platform_relay_upstream_unreachable"
