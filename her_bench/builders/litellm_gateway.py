"""Per-run LiteLLM gateway (Anthropic Messages in -> provider API out) for Claude Code builders on non-Anthropic
models without an Anthropic-format endpoint (Gemini, OpenAI).

Chain::

    claude -> AnthropicRelay (capture A: Anthropic side) -> LiteLLM proxy (127.0.0.1:<random>, per-run random
    master key) -> provider capture relay (capture B: provider side, auth headers recorded as presence only)
    -> provider API

* LiteLLM config: one ``model_name`` (= the builder model id) -> ``<provider>/<model>``, ``api_key`` from
  ``os.environ/<provider key variable>``, ``api_base`` = the capture-B relay; telemetry off, no callbacks, local model
  cost map, no database, ``drop_params: false`` (unsupported parameters fail instead of being dropped).
* The provider key exists only in the LiteLLM child environment (never in the Claude Code environment, a config file,
  argv or a capture). The LiteLLM child's HTTP(S) proxy is capture B, so any other outbound attempt is recorded and
  refused (403).
* Effort: Claude Code sends ``thinking: {type: adaptive}`` + ``output_config.effort``; LiteLLM maps it to the
  provider's reasoning setting (Gemini ``thinkingConfig.thinkingLevel``; OpenAI ``reasoning_effort``). The audit
  checks it on every provider-side request.
* Gemini: Google sometimes ends a generate response with ``finishReason MALFORMED_FUNCTION_CALL``, which LiteLLM maps
  to ``end_turn``; the Gemini capture relay re-sends the identical request once in that case (both attempts recorded
  and billed; the downstream sees only the final attempt).

LiteLLM is pinned by the agent config (``litellm[proxy]==<version>``); the ``litellm`` entry is resolved from PATH
or the configured binary environment variable.
"""
from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import time
from pathlib import Path

from ..io import ProtocolError
from . import gemini as gmb
from ._common import base_environment, fresh_home, launcher, num, resolve_cli, stop_process_tree

STARTUP_SECONDS = 180
# Gemini's documented bypass value that LiteLLM replays when the client did not round-trip the real thought
# signature of an earlier functionCall part.
DUMMY_SIGNATURE = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="
MALFORMED = "MALFORMED_FUNCTION_CALL"
PROVIDERS = ("gemini", "openai")


def check_gateway_config(gw):
    for key in ("kind", "cli", "provider", "provider_model", "provider_base_url", "provider_key_env"):
        if not gw.get(key):
            raise ProtocolError("gateway config missing " + key)
    if gw["kind"] != "litellm":
        raise ProtocolError("only the LiteLLM gateway is supported")
    if gw["provider"] not in PROVIDERS or not gw["provider_model"].startswith(gw["provider"] + "/"):
        raise ProtocolError("gateway provider/provider_model mismatch")
    return gw


def installed_litellm_version():
    try:
        from importlib.metadata import version
        return version("litellm")
    except Exception:  # noqa: BLE001  litellm may live in another environment
        return None


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def render_config(*, model_alias, provider_model, api_base, key_env):
    # Flat YAML written by hand; secrets only by os.environ/ reference.
    return ("model_list:\n"
            "  - model_name: %s\n"
            "    litellm_params:\n"
            "      model: %s\n"
            "      api_key: os.environ/%s\n"
            "      api_base: %s\n"
            "litellm_settings:\n"
            "  telemetry: false\n"
            "  drop_params: false\n"
            "  callbacks: []\n"
            "  success_callback: []\n"
            "  failure_callback: []\n"
            "general_settings:\n"
            "  master_key: os.environ/LITELLM_MASTER_KEY\n"
            "  disable_spend_logs: true\n"
            "  disable_adding_master_key_hash_to_db: true\n") % (json.dumps(model_alias), json.dumps(provider_model),
                                                                  key_env, json.dumps(api_base))


def make_retrying_relay(retries=1):
    """Gemini capture relay that re-sends a generate request once when the response carries MALFORMED_FUNCTION_CALL."""
    import json as _json

    class RetryingCaptureRelay(gmb.CaptureRelay):
        def _handler(self):
            relay = self
            base = gmb.CaptureRelay._handler(self)

            class H(base):
                def _forward(self):
                    if self._side():
                        return
                    if "GenerateContent" not in self.path:
                        return base._forward(self)
                    n = int(self.headers.get("Content-Length") or 0)
                    raw = self.rfile.read(n) if n else b""
                    try:
                        body = _json.loads(raw) if raw else None
                    except ValueError:
                        body = {"_unparsed_bytes": len(raw)}
                    headers = {k: v for k, v in self.headers.items() if k.lower() in relay.FORWARD}
                    headers["Accept-Encoding"] = "identity"
                    final = None
                    for attempt in range(retries + 1):
                        row = {"kind": "api", "method": self.command, "path": self.path, "time": time.time(),
                               "secret_headers_present": sorted(k.lower() for k in self.headers if k.lower() in relay.SECRET),
                               "request_headers": {k: v for k, v in headers.items() if k.lower() not in relay.SECRET},
                               "request": body, "attempt": attempt + 1}
                        try:
                            up = relay.session.request(self.command, relay.upstream + self.path, data=raw or None,
                                                       headers=headers, timeout=gmb.UPSTREAM_TIMEOUT)
                            data = up.content
                        except Exception as exc:  # noqa: BLE001
                            row.update(status=502, upstream_error="%s: %s" % (type(exc).__name__, str(exc)[:300]))
                            relay._write(row)
                            final = (502, "application/json", _json.dumps({"error": {"code": 502,
                                     "message": "relay: upstream unreachable", "status": "UNAVAILABLE"}}).encode())
                            break
                        text = data.decode("utf8", errors="replace")
                        malformed = up.status_code == 200 and MALFORMED in text
                        row.update(status=up.status_code, response_raw=text, malformed_function_call=malformed)
                        if malformed and attempt < retries:
                            row["retried"] = True
                            relay._write(row)
                            continue
                        relay._write(row)
                        final = (up.status_code, up.headers.get("Content-Type", "application/json"), data)
                        break
                    code, ctype, data = final
                    self.send_response(code)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _forward
            return H

    return RetryingCaptureRelay


# ---------------------------------------------------------------- OpenAI-side capture analysis
def _openai_kind(row):
    path = (row.get("path") or "").split("?")[0].rstrip("/")
    if path.endswith("/chat/completions"):
        return "chat"
    if path.endswith("/responses"):
        return "responses"
    return None


def _openai_objects(row):
    raw = row.get("response_raw") or ""
    out = []
    if "data:" in raw:
        for line in raw.splitlines():
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                try:
                    out.append(json.loads(line[5:].strip()))
                except ValueError:
                    pass
    else:
        try:
            out.append(json.loads(raw))
        except ValueError:
            pass
    return [o for o in out if isinstance(o, dict)]


def openai_usage(rows):
    """Sum of provider usage: input_tokens = prompt/input - cached, cached_input_tokens, output_tokens (incl.
    reasoning), reasoning_output_tokens (subset). None when absent."""
    total, n = {}, 0
    for r in rows:
        kind = _openai_kind(r)
        if r.get("kind") != "api" or kind is None or r.get("status") != 200:
            continue
        usage = None
        for o in _openai_objects(r):
            u = o.get("usage") if kind == "chat" else ((o.get("response") or {}).get("usage") or o.get("usage"))
            if isinstance(u, dict):
                usage = u
        if not usage:
            continue
        if kind == "chat":
            prompt, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        else:
            prompt, out = usage.get("input_tokens"), usage.get("output_tokens")
            cached = (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0
            reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
        if not num(prompt) or not num(out):
            continue
        for k, v in (("input_tokens", prompt - cached), ("cached_input_tokens", cached), ("output_tokens", out),
                     ("reasoning_output_tokens", reasoning)):
            total[k] = total.get(k, 0) + int(v)
        n += 1
    return (total or None), n


class LiteLLMGateway:
    def __init__(self, gw, *, run_dir, provider_key, model_alias, provider_upstream=None, environ=None):
        self.gw = check_gateway_config(gw)
        self.run_dir = Path(run_dir)
        self.model_alias = model_alias
        self.master_key = "sk-gw-" + secrets.token_hex(16)
        self._provider_key = provider_key
        self.environ = os.environ if environ is None else environ
        self.entry = resolve_cli(gw["cli"], self.environ)
        self.dir = self.run_dir / "gateway"
        self.dir.mkdir(parents=True, exist_ok=True)
        retries = int(gw.get("malformed_function_call_retries", 0)) if gw["provider"] == "gemini" else 0
        relay_cls = make_retrying_relay(retries) if retries else gmb.CaptureRelay
        self.capture_name = "%s_capture.jsonl.gz" % gw["provider"]
        self.provider_relay = relay_cls(provider_upstream or gw["provider_base_url"], self.dir / self.capture_name)
        self.proc, self.url, self._started, self.log = None, None, False, None

    def environment(self):
        env = base_environment(self.environ, proxies=False)
        fresh_home(env, self.dir / "home", self.dir / "tmp")
        relay = self.provider_relay.url
        env.update({self.gw["provider_key_env"]: self._provider_key, "LITELLM_MASTER_KEY": self.master_key,
                    "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_TELEMETRY": "False", "LITELLM_LOG": "ERROR",
                    "DISABLE_ADMIN_UI": "True", "NO_DOCS": "True", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
                    "HTTP_PROXY": relay, "HTTPS_PROXY": relay, "http_proxy": relay, "https_proxy": relay,
                    "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
        return env

    def start(self):
        self.provider_relay.__enter__()
        self._started = True
        port = _free_port()
        cfg = self.dir / "litellm_config.yaml"
        cfg.write_text(render_config(model_alias=self.model_alias, provider_model=self.gw["provider_model"],
                                     api_base=self.provider_relay.url, key_env=self.gw["provider_key_env"]),
                       encoding="utf8", newline="\n")
        env = self.environment()
        self._provider_key = None
        self.url = "http://127.0.0.1:%d" % port
        self.log = (self.dir / "litellm.log").open("wb")
        self.proc = subprocess.Popen(launcher(self.entry, self.environ) + ["--config", str(cfg), "--host", "127.0.0.1",
                                     "--port", str(port), "--num_workers", "1"], cwd=str(self.dir), env=env,
                                     stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=(os.name != "nt"))
        env = None
        import requests
        s = requests.Session()
        s.trust_env = False
        t0 = time.monotonic()
        while time.monotonic() - t0 < STARTUP_SECONDS:
            if self.proc.poll() is not None:
                raise ProtocolError("LiteLLM gateway exited during startup (platform); see gateway/litellm.log")
            try:
                if s.get(self.url + "/health/liveliness", timeout=2).status_code == 200:
                    self.startup_seconds = time.monotonic() - t0
                    return self
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        raise ProtocolError("LiteLLM gateway did not become ready (platform)")

    def stop(self):
        stop_process_tree(self.proc)
        if self.log is not None and not self.log.closed:
            self.log.close()
        if self._started:
            self.provider_relay.__exit__(None, None, None)
            self._started = False

    def secrets_for_scan(self):
        return [self.master_key]

    def forget_secrets(self):
        self._provider_key = None

    def audit(self, *, allowed_tools, expected_effort):
        rows = gmb.read_capture(self.dir / self.capture_name)
        result = self._audit_gemini(rows, allowed_tools, expected_effort) if self.gw["provider"] == "gemini" \
            else self._audit_openai(rows, allowed_tools, expected_effort)
        installed = installed_litellm_version()
        result.update(litellm_version_configured=self.gw["cli"]["version"], litellm_version_detected=installed,
                      startup_seconds=getattr(self, "startup_seconds", None))
        if installed and installed != self.gw["cli"]["version"]:
            result["warnings"].append("litellm_version_differs:%s" % installed)
        return result

    def _common(self, rows, errors):
        side = [r for r in rows if r.get("kind") == "side_channel_refused"]
        if side:
            errors.append("gateway_side_channel_attempts:%d" % len(side))
        return [{"method": r.get("method"), "target": r.get("target")} for r in side]

    def _audit_gemini(self, rows, allowed_tools, expected_effort):
        errors, warnings = [], []
        gen = [r for r in rows if gmb.is_generate(r)]
        if not gen:
            errors.append("no_provider_generate_request")
        models = sorted({str(gmb._model_of(r.get("path"))) for r in gen})
        want = self.gw["provider_model"].split("/", 1)[-1]
        if any(m != want for m in models):
            errors.append("unexpected_provider_model:" + ",".join(models))
        levels, tools = set(), set()
        for r in gen:
            body = r.get("request") or {}
            gc = body.get("generationConfig") or body.get("generation_config") or {}
            tc = gc.get("thinkingConfig") or gc.get("thinking_config") or {}
            levels.add(str(tc.get("thinkingLevel") or tc.get("thinking_level")).lower())
            for t in body.get("tools") or []:
                for f in (t.get("functionDeclarations") or t.get("function_declarations") or []):
                    tools.add(str(f.get("name")))
        if gen and levels != {expected_effort}:
            errors.append("unexpected_thinking_level:" + ",".join(sorted(levels)))
        extra = sorted(tools - set(allowed_tools))
        if extra:
            errors.append("provider_tools_exceed_release:" + ",".join(extra))
        side = self._common(rows, errors)
        other = [r for r in rows if r.get("kind") == "api" and not gmb.is_generate(r)]
        if other:
            errors.append("gateway_non_generate_requests:%d" % len(other))
        if any(r.get("secret_headers_present") != ["x-goog-api-key"] for r in gen):
            warnings.append("provider_auth_header_unexpected")
        parts = [p for r in gen for c in (r.get("request") or {}).get("contents") or [] for p in c.get("parts") or []
                 if "functionCall" in p or "function_call" in p]
        sig = [p.get("thoughtSignature") or p.get("thought_signature") for p in parts]
        with_sig = sum(1 for s in sig if s)
        dummy = sum(1 for s in sig if s == DUMMY_SIGNATURE)
        if parts and with_sig < len(parts):
            warnings.append("function_call_parts_without_thought_signature:%d/%d" % (len(parts) - with_sig, len(parts)))
        if dummy:
            warnings.append("function_call_parts_with_dummy_thought_signature:%d/%d" % (dummy, len(parts)))
        malformed = sum(1 for r in gen if r.get("malformed_function_call"))
        retried = sum(1 for r in gen if r.get("retried"))
        if malformed:
            warnings.append("provider_malformed_function_call:%d (retried %d)" % (malformed, retried))
        usage, n = gmb.usage_from_capture(rows)
        return {"version": "cc-gateway-audit-gemini-1", "errors": errors, "warnings": warnings,
                "provider_requests": len(gen), "provider_models": models, "reasoning_levels": sorted(levels),
                "provider_tools": sorted(tools), "side_channels": side, "function_call_parts": len(parts),
                "function_call_parts_with_signature": with_sig, "function_call_parts_dummy_signature": dummy,
                "malformed_function_call": malformed, "malformed_retried": retried,
                "provider_usage": usage, "provider_usage_rows": n,
                "provider_usage_convention": "Gemini usageMetadata: input_tokens = prompt - cached; output = candidates + thoughts"}

    def _audit_openai(self, rows, allowed_tools, expected_effort):
        errors, warnings = [], []
        api = [r for r in rows if r.get("kind") == "api"]
        gen = [r for r in api if _openai_kind(r)]
        if not gen:
            errors.append("no_provider_generate_request")
        other = [r for r in api if not _openai_kind(r)]
        if other:
            errors.append("gateway_non_generate_requests:%d" % len(other))
        models = sorted({str((r.get("request") or {}).get("model")) for r in gen})
        want = self.gw["provider_model"].split("/", 1)[-1]
        if any(m != want for m in models):
            errors.append("unexpected_provider_model:" + ",".join(models))
        efforts, tools = set(), set()
        for r in gen:
            body = r.get("request") or {}
            efforts.add(str(body.get("reasoning_effort") or (body.get("reasoning") or {}).get("effort")).lower())
            for t in body.get("tools") or []:
                if isinstance(t, dict):
                    tools.add(str((t.get("function") or {}).get("name") or t.get("name")))
        if gen and efforts != {expected_effort}:
            errors.append("unexpected_reasoning_effort:" + ",".join(sorted(efforts)))
        extra = sorted(tools - set(allowed_tools))
        if extra:
            errors.append("provider_tools_exceed_release:" + ",".join(extra))
        side = self._common(rows, errors)
        if any(r.get("secret_headers_present") != ["authorization"] for r in gen):
            warnings.append("provider_auth_header_unexpected")
        usage, n = openai_usage(rows)
        return {"version": "cc-gateway-audit-openai-1", "errors": errors, "warnings": warnings,
                "provider_requests": len(gen), "provider_models": models, "reasoning_levels": sorted(efforts),
                "provider_tools": sorted(tools), "side_channels": side,
                "provider_usage": usage, "provider_usage_rows": n,
                "provider_usage_convention": "OpenAI usage: input_tokens = prompt/input - cached; output incl. reasoning"}

