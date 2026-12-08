"""DeepSeek builder: a DeepSeek model inside the DeepSeek Harness CLI ``dsh`` (headless profile) with its default
system prompt.

dsh is a plugin tree: a profile is an ordered stack of bundle patches. The shipped ``headless`` profile (one fresh
persisted session, task on stdin, final answer out, exit) is booted with ONE per-run ``--patch`` overlay.

Isolation (post-run audited; not an OS isolation boundary):

* fresh per-run ``DSH_HOME=<run_dir>/dsh_home`` (the session JSONL log = exact trajectory lands there and is kept) and
  fresh home/profile/temp directories, so the user's ``~/.dsh`` and ``~/.agents`` are never read; minimal inherited
  environment;
* empty workspace with no ``AGENTS.md``/``CLAUDE.md``/``*.local.md``/``.git`` in it or any ancestor and no
  ``.env``/``.agents``/``.dsh`` in it;
* tools: every model-facing tool row of the base bundle is disabled in the overlay (shell, jobs, file read/write/edit,
  file search, web search/fetch, skills, sub-agents, workflows, todo, goal, plan mode, MCP resources) and exactly one
  MCP client row is inserted: the controller server -> tools ``mcp__<server>__container_*``; workspace instruction
  discovery, session-title requests, session-log/plugin-inventory request extensions, telemetry, the multi-provider
  adapter, the account route and the spill-to-host-file policy are disabled. dsh spawns a stdio MCP server twice
  (protocol probe + serving process); ``dsh_mcp_shim.py`` answers the probe so the controller server starts once;
* model route: the native DeepSeek adapter (Anthropic-format Messages at the configured base URL), the configured
  model and reasoning effort;
* authentication: ``DEEPSEEK_API_KEY`` from the parent environment, named in the overlay's ``apiKeyEnv`` and passed
  only in the dsh child environment (blanked for the controller MCP child); after the run every file of the run
  directory is scanned for the key.

Post-run audit over the session log: the tool schemas sent, provider/model/effort requested, the system prompt,
injected user messages and every tool call must match the release; otherwise the call is spent and its result is not
accepted. A call to a tool never offered to the model that dsh itself answered with its unknown-tool error (nothing
ran) is only a warning. Usage = sum of assistant message usage; None when absent. Reading the zstd-compressed session
log needs the ``zstandard`` package. Provider rate/usage limits raise ``ProviderRateLimit``.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from ..io import ProtocolError, ProviderRateLimit, digest, file_hash, write_json
from ..runtime_contracts import run_process_tree
from ..schema_checks import validate_application_schema
from ._common import (ancestor_context, api_key, base_environment, check_timeout, decode_final_json, fresh_home,
                      keys_in_environment, launcher, mcp_environment, scan_for_secret, schema_instruction)

SHIM = Path(__file__).resolve().parent / "dsh_mcp_shim.py"
PROVIDER = "deepseek-official"
EFFORTS = ("low", "high", "max")  # DeepSeek thinking efforts
PROFILE = "headless"
CONTEXT_FILES = ("AGENTS.md", "CLAUDE.md", "AGENTS.local.md", "CLAUDE.local.md", ".git")
CWD_CONTEXT = (".env", ".agents", ".dsh", ".claude", ".codex")
RATE_LIMIT_TEXT = re.compile(r"(?i)\bRATE_LIMIT\b|\bQUOTA\b|rate[ _-]?limit|too many requests|\b429\b|insufficient[ _]balance|"
                             r"quota|\b402\b|server overloaded|\bHTTP_429\b")
ROLES = {"builder"}
# Base-bundle rows switched off by the per-run overlay (row ids of dsh 0.2.0-rc.2).
DISABLED_ROWS = (
    # model-facing built-in tools
    "tool-bash", "tool-pwsh", "tool-jobs", "tool-fs", "tool-fs-search", "tool-skill", "tool-subagent-control",
    "tool-subagent-list-agents", "tool-subagent", "tool-subagent-fork", "tool-workflow", "tool-todo", "tool-goal",
    "tool-ralph", "tool-web", "tool-plugin-manager", "plan-mode", "mcp-resources",
    # services behind those tools / extra agents
    "skill", "skill-filesystem", "skill-badge", "subagent", "subagent-spawn-in-process", "subagent-fork-in-process",
    "workflow-ptc", "ptc-runtime", "goal", "goal-round-driver", "command-goal", "web", "web-search-deepseek",
    "web-fetch-http", "jobs",
    # context injection from the host (workspace / user-global AGENTS.md, CLAUDE.md)
    "agent-instructions",
    # outbound side channels and extra model requests
    "session-title-llm", "session-log-deepseek", "plugin-package-inventory-deepseek", "otel", "session-telemetry-otel",
    "llm-pi-ai", "llm-deepseek-account", "deepseek-account",
    # oversized results would be spilled to a host file retrievable only with the disabled file read tool
    "spill-policy", "spill-local",
)


def _y(value):
    """YAML flow value (JSON is valid YAML 1.2 flow; nothing is evaluated)."""
    return json.dumps(value, ensure_ascii=False)


def mcp_env(spec, environ=None):
    return mcp_environment(spec, environ)


def render_patch(*, model, effort, base_url, mcp_servers, cwd, key_env, tool_timeout_ms=120000, environ=None):
    """The per-run overlay (applied last, after bundle/profile/home layers). No credential in it."""
    lines = ["# One run. No credential here: the key comes from env %s (apiKeyEnv)." % key_env]
    for rid in DISABLED_ROWS:
        lines += ["- id: %s" % rid, "  disabled: true"]
    lines += [
        "- id: llm-deepseek",
        "  config: " + _y({"apiKeyEnv": key_env, "baseURL": base_url, "thinking": "enabled", "reasoningEffort": effort}),
        "- id: agent-default-model",
        "  config: " + _y({"provider": PROVIDER, "model": model}),
        "- id: session-query-sqlite",
        "  config: " + _y({"path": ":memory:", "openAt": "never"}),
        "- insert:",
    ]
    for name, spec in sorted(mcp_servers.items()):
        cfg = {"serverName": name, "transport": "stdio", "command": sys.executable,
               "args": ["-I", str(SHIM), "--", spec["command"], *list(spec.get("args", []))],
               "env": mcp_env(spec, environ), "cwd": str(cwd), "failOnStartupError": True,
               "toolCallTimeoutMs": int(spec.get("tool_timeout_sec", tool_timeout_ms / 1000) * 1000),
               "reconnect": {"enabled": False}}
        lines += ["    - id: %s" % _y("controller-mcp-" + name), "      name: '@deepseek-ai/dsh-mcp-client'",
                  "      config: " + _y(cfg)]
    return "\n".join(lines) + "\n"


def child_environment(*, os_home, dsh_home, tmp, key, key_env="DEEPSEEK_API_KEY", environ=None):
    """Minimal environment for the dsh child: fresh home, no inherited provider variables, the key under key_env."""
    env = base_environment(environ)
    fresh_home(env, os_home, tmp)
    env.update(DSH_HOME=str(dsh_home), DSH_TELEMETRY_MODE="DISABLED", DSH_TELEMETRY_DISABLED="1", NO_COLOR="1", CI="1")
    if key is not None:
        env[key_env] = key
    return env


def parse_json_stream(text):
    """`dsh --profile headless --json` stdout: session, status, text, thinking, tool_call, tool_result, final, error."""
    rows, unknown = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            unknown.append(line[:200])
    by = lambda t: [r for r in rows if isinstance(r, dict) and r.get("type") == t]  # noqa: E731
    return {"rows": len(rows), "session": by("session"), "tool_calls": by("tool_call"), "tool_calls_results": by("tool_result"), "errors": by("error"),
            "finals": by("final"), "unknown": unknown, "types": sorted({str(r.get("type")) for r in rows if isinstance(r, dict)})}


def session_logs(dsh_home):
    """dsh 0.2.0-rc.2 writes sessions/<cwd-slug>/<session-id>/session.v4.jsonl.zstd (zstd-compressed JSONL)."""
    root = Path(dsh_home, "sessions")
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.zstd")))


def read_log_text(path):
    data = Path(path).read_bytes()
    if str(path).endswith(".zstd"):
        try:
            import zstandard
        except ImportError as exc:
            raise ProtocolError("The zstandard package is required to read dsh session logs") from exc
        data = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
    return data.decode("utf8", errors="replace")


def parse_log(path):
    recs = []
    for line in read_log_text(path).splitlines():
        if line.strip():
            try:
                recs.append(json.loads(line))
            except ValueError:
                recs.append({"type": "__unparsed__"})
    return recs


def _events(recs):
    """Session log rows are SessionEvent-like {seq,time,type,data}; tolerate a wrapping 'event' key."""
    out = []
    for r in recs:
        e = r.get("event") if isinstance(r.get("event"), dict) and "type" in r["event"] else r
        if isinstance(e, dict) and "type" in e:
            out.append(e)
    return out


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def usage_from_logs(logs):
    total, n = {}, 0
    for recs in logs:
        for e in _events(recs):
            if e.get("type") not in ("assistant/message", "assistant/attempt"):
                continue
            u = (e.get("data") or {}).get("usage")
            if not isinstance(u, dict):
                continue
            got = False
            for src, dst in (("inputTokens", "input_tokens"), ("cacheReadTokens", "cached_input_tokens"),
                             ("cacheWriteTokens", "cache_write_input_tokens"), ("outputTokens", "output_tokens")):
                # (reasoningTokens, when reported, is a subset of outputTokens -> not added separately)
                if _num(u.get(src)):
                    total[dst] = total.get(dst, 0) + int(u[src])
                    got = True
            n += got
    return (total or None), n


def _text(msg):
    c = (msg or {}).get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and isinstance(b.get("text"), str))
    return ""


def audit_logs(logs, *, allowed_tools, mcp_server, expected_model, expected_effort, real_home, prompt):
    """Post-run audit over the exact session event logs. Not pre-execution enforcement or OS isolation."""
    errors, context_errors, warnings = [], [], []
    allowed = set(allowed_tools)
    evs = [e for recs in logs for e in _events(recs)]
    headers = [(e.get("data") or {}).get("header") or {} for e in evs if e.get("type") == "request/header"]
    contexts = [e.get("data") or {} for e in evs if e.get("type") == "request/context"]
    systems = [_text((e.get("data") or {}).get("message")) for e in evs if e.get("type") == "system/message"]
    users = [(e.get("data") or {}) for e in evs if e.get("type") == "user/message"]
    calls = [(e.get("data") or {}) for e in evs if e.get("type") == "tool/call"]
    results = [(e.get("data") or {}) for e in evs if e.get("type") == "tool/result"]
    if len(logs) != 1:
        warnings.append("session_logs:%d" % len(logs))
    if not headers:
        errors.append("missing_request_header")
    exposed = sorted({t.get("name") for h in headers for t in (h.get("tools") or [])})
    if set(exposed) - allowed:
        context_errors.append("tools_sent_to_model_exceed_release:" + ",".join(sorted(set(exposed) - allowed)))
    mcp_ok = set(exposed) >= {t for t in allowed if t.startswith("mcp__%s__" % mcp_server)}
    for sp in systems:
        if real_home and real_home.lower().replace("\\", "/") in sp.lower().replace("\\", "/"):
            context_errors.append("system_prompt_mentions_real_user_home")
        if "SKILL.md" in sp or "AGENTS.md" in sp and "<system-reminder>" in sp:
            context_errors.append("system_prompt_mentions_skills_or_instructions")
    injected = [u for u in users if _text(u).strip() != prompt.strip()]
    for u in injected:
        t = _text(u)
        if "AGENTS.md" in t or "CLAUDE.md" in t or "SKILL.md" in t or (real_home and real_home.lower() in t.lower()):
            context_errors.append("injected_user_message_with_host_context")
    models = sorted({str((h.get("config") or {}).get("model")) for h in headers if (h.get("config") or {}).get("model")}
                    | {str(c.get("model")) for c in contexts if c.get("model")})
    providers = sorted({str((h.get("config") or {}).get("provider")) for h in headers if (h.get("config") or {}).get("provider")}
                       | {str(c.get("provider")) for c in contexts if c.get("provider")})
    if headers and models != [expected_model]:
        errors.append("unexpected_model_requested:" + ",".join(models))
    if headers and providers != [PROVIDER]:
        errors.append("unexpected_provider:" + ",".join(providers))
    efforts = sorted({str((h.get("config") or {}).get("reasoningEffort", (h.get("adapterDefaults") or {}).get("reasoningEffort")))
                      for h in headers})
    if expected_effort is not None and headers and efforts != [expected_effort]:
        errors.append("unexpected_reasoning_effort:" + ",".join(efforts))
    bad_calls = [c.get("name") for c in calls if c.get("name") not in allowed]
    if sorted(str(c.get("callId")) for c in calls) != sorted(str((r.get("message") or {}).get("toolCallId", (r.get("message") or {}).get("callId"))) for r in results):
        warnings.append("tool_call_result_mismatch")
    if any(e.get("type") == "__unparsed__" for e in evs):
        warnings.append("unparsed_log_lines")
    status = ("rejected_observed_activity" if bad_calls else
              "context_violation" if context_errors else
              "mcp_unavailable" if headers and not mcp_ok else
              "incomplete" if errors else "admissible")
    return {"version": "dsh-session-admissibility-1", "status": status, "errors": errors, "context_errors": context_errors,
            "warnings": warnings, "tools_sent_to_model": exposed, "models_requested": models, "providers_requested": providers,
            "reasoning_efforts_requested": efforts, "system_prompt_sha256": [digest(s) for s in systems],
            "system_prompt_chars": [len(s) for s in systems], "injected_user_messages": len(injected),
            "observed_tool_calls": len(calls), "observed_tool_names": sorted({str(c.get("name")) for c in calls}),
            "disallowed_tool_calls": bad_calls, "formal_isolation_verified": False,
            "pre_execution_enforcement": "built-in tool plugins not mounted (overlay disabled rows) -> only the MCP tools are registered; post-run audit"}


REFUSED_RULE = "refused-unavailable-tool rule"


def refused_unavailable_downgrade(audit, out):
    """A disallowed tool call is only a warning when the tool was never offered to the model (not in the request's
    tool list) AND dsh itself answered it with its unknown-tool error, i.e. nothing ran. Any other out-of-profile
    activity (offered tool, non-error or missing result, different error) still rejects the session."""
    if audit["status"] != "rejected_observed_activity":
        return
    offered = set(audit.get("tools_sent_to_model") or [])
    results = {r.get("callId"): r for r in out.get("tool_calls_results", [])}
    bad = [c for c in out["tool_calls"] if c.get("tool", c.get("name")) in set(map(str, audit["disallowed_tool_calls"]))]
    def refused(c):
        name = c.get("tool", c.get("name"))
        r = results.get(c.get("callId"))
        return (name not in offered and r is not None and r.get("status") == "error"
                and isinstance(r.get("result"), str) and r["result"].startswith('Error: unknown tool "%s"' % name))
    if not bad or not all(refused(c) for c in bad):
        return
    if set(map(str, audit["disallowed_tool_calls"])) - {str(c.get("tool", c.get("name"))) for c in bad}:
        return
    audit["refused_unavailable_tool_calls"] = [{"callId": c.get("callId"), "tool": c.get("tool", c.get("name"))} for c in bad]
    audit["disallowed_tool_calls"] = []
    audit["warnings"] = list(audit["warnings"]) + ["refused_unavailable_tool_calls:%d" % len(bad)]
    audit["amendment_rule"] = REFUSED_RULE
    audit["status"] = ("context_violation" if audit["context_errors"] else
                       "incomplete" if audit["errors"] else "admissible")


class DeepseekBuilderRunner:
    """``dsh --profile headless --patch <overlay> --json`` (task on stdin) as a native builder; ``run`` returns the same
    record as ``ClaudeNativeRunner.run``."""

    KEY_LABEL = "DEEPSEEK-KEY"

    def __init__(self, *, binary, model, reasoning_effort, ledger, audit_root, timeout_seconds=900,
                 tool_profile="bounded_mcp", mcp_servers=None, permission_profile=None,
                 system_prompt=None, config=None, base_url=None, environ=None):
        if config is None:
            raise ProtocolError("DeepSeek builder needs its agent config")
        self.cfg = config
        if model != config["model"] or reasoning_effort != config["effort"]:
            raise ProtocolError("DeepSeek runner model/effort must match the agent config")
        if reasoning_effort not in EFFORTS:
            raise ProtocolError("DeepSeek effort must be one of %s" % (EFFORTS,))
        if system_prompt:
            raise ProtocolError("DeepSeek builder keeps the agent's own default system prompt")
        if tool_profile != "bounded_mcp" or not mcp_servers:
            raise ProtocolError("DeepSeek builder supports only the bounded MCP profile")
        check_timeout(timeout_seconds)
        self.binary = Path(binary).resolve()
        if not self.binary.is_file():
            raise ProtocolError("dsh entry not found: %s" % binary)
        self.model, self.effort = model, reasoning_effort
        self.reasoning_effort = reasoning_effort
        self.ledger, self.audit_root, self.timeout = ledger, Path(audit_root).resolve(), timeout_seconds
        self.mcp_servers = {k: dict(v) for k, v in mcp_servers.items()}
        self.permission_profile = permission_profile  # recorded only: no host tools are mounted
        self.base_url = base_url or config["base_url"]
        self.key_env = config["api_key_env"]
        self.environ = environ
        self.tool_profile = tool_profile

    def allowed_tools(self):
        return ["mcp__%s__%s" % (server, tool) for server, spec in sorted(self.mcp_servers.items())
                for tool in spec.get("enabled_tools", [])]

    def command(self, patch_path):
        return launcher(self.binary, self.environ) + ["--profile", PROFILE, "--patch", str(patch_path), "--json"]

    def prepare_home(self, run_dir, workspace):
        dsh_home, os_home, tmp = run_dir / "dsh_home", run_dir / "os_home", run_dir / "tmp"
        dsh_home.mkdir(parents=True)
        patch = run_dir / "run_overlay.cordis.yml"
        patch.write_text(render_patch(model=self.model, effort=self.effort, base_url=self.base_url,
                                      mcp_servers=self.mcp_servers, cwd=workspace, key_env=self.key_env, environ=self.environ),
                         encoding="utf8", newline="\n")
        return dsh_home, os_home, tmp, patch

    def _launch(self, args, *, prompt, cwd, env, run_dir, timeout):
        with (run_dir / "events.jsonl").open("wb") as out, (run_dir / "stderr.txt").open("wb") as err:
            return run_process_tree(args, input=prompt.encode("utf8"), cwd=cwd, env=env, stdout=out, stderr=err, timeout=timeout)

    def run(self, *, workspace, prompt, output_schema=None, role="builder", images=None, timeout_seconds=None):
        if role not in ROLES:
            raise ProtocolError("DeepSeek runner is a builder agent only")
        if images:
            raise ProtocolError("Image input is not released to the DeepSeek builder")
        workspace = Path(workspace).resolve(strict=True)
        if not workspace.is_dir() or any(workspace.iterdir()) or not isinstance(prompt, str) or not prompt.strip():
            raise ProtocolError("DeepSeek run needs a fresh empty workspace and a prompt")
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
        dsh_home, os_home, tmp, patch = self.prepare_home(run_dir, workspace)
        if output_schema is not None:
            write_json(run_dir / "schema.json", output_schema)
        (run_dir / "task.txt").write_text(full_prompt, encoding="utf8", newline="\n")
        args = self.command(patch)
        request = {"prompt": prompt, "workspace": str(workspace), "output_schema": output_schema, "images": []}
        write_json(run_dir / "request.json", request)
        allowed = self.allowed_tools()
        invocation = {"args": args, "stdin": "task.txt", "binary_sha256": file_hash(self.binary),
                      "cli_package": self.cfg["cli"]["package"], "cli_version_documented": self.cfg["cli"]["version"],
                      "config_hash": digest(args), "overlay_sha256": file_hash(patch), "base_url": self.base_url,
                      "provider": PROVIDER, "model": self.model, "effort": self.effort, "tool_profile": self.tool_profile,
                      "allowed_tools": allowed, "disabled_rows": list(DISABLED_ROWS),
                      "mcp_servers_configured": sorted(self.mcp_servers), "permission_profile_requested": self.permission_profile,
                      "system_prompt_mode": "dsh_headless_default",
                      "credential_channel": "env %s (apiKeyEnv) in the dsh child only" % self.key_env,
                      "bare_model_equivalence": False, "session_policy": "fresh DSH_HOME per call; the session log is the exact trajectory",
                      "formal_isolation_verified": False, "workspace_is_security_boundary": False,
                      "caveat": "Built-in tool plugins not mounted; not OS read isolation."}
        write_json(run_dir / "invocation.json", invocation)
        call_id = self.ledger.reserve(role=role, model=self.model, effort=self.effort,
                                      request_hash=digest(request), artifact_directory=str(run_dir))
        start, status, usage, key = time.monotonic(), "failed", None, None
        metadata = dict(invocation, transport="deepseek_harness_native_agent", automatic_outer_retry=False,
                        usage_convention="input_tokens excludes cached_input_tokens (dsh inputTokens = uncached)")
        try:
            try:
                key = api_key(self.key_env, self.environ)
                env = child_environment(os_home=os_home, dsh_home=dsh_home, tmp=tmp, key=key, key_env=self.key_env,
                                        environ=self.environ)
                metadata["environment_keys"] = sorted(env)
                metadata["credential_variables"] = keys_in_environment(env)
                try:
                    proc = self._launch(args, prompt=full_prompt, cwd=workspace, env=env, run_dir=run_dir, timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    status = "timeout"
                    raise ProtocolError("dsh timed out; process tree terminated, no automatic retry") from exc
            finally:
                env = None
            metadata["exit_code"] = proc.returncode
            out = parse_json_stream((run_dir / "events.jsonl").read_text(encoding="utf8", errors="replace"))
            log_paths = session_logs(dsh_home)
            logs = [parse_log(p) for p in log_paths]
            for i, p in enumerate(log_paths):  # plain-text copy of the exact (zstd) session log for auditors
                (run_dir / ("session_log_%d.jsonl" % i)).write_text(read_log_text(p), encoding="utf8", newline="\n")
            usage, usage_rows = usage_from_logs(logs)
            metadata.update(usage_rows=usage_rows,
                            session_logs=[{"path": p.relative_to(run_dir).as_posix(), "sha256": file_hash(p)} for p in log_paths])
            real_home = (self.environ or os.environ).get("USERPROFILE") or (self.environ or os.environ).get("HOME") or str(Path.home())
            audit = audit_logs(logs, allowed_tools=allowed, mcp_server=next(iter(sorted(self.mcp_servers))),
                               expected_model=self.model, expected_effort=self.effort, real_home=real_home, prompt=full_prompt)
            if not logs:
                audit["errors"].append("session_log_missing")
                if audit["status"] in ("admissible", "mcp_unavailable"):
                    audit["status"] = "incomplete"
            stdout_bad = [c.get("tool", c.get("name")) for c in out["tool_calls"] if c.get("tool", c.get("name")) not in set(allowed)]
            if stdout_bad and audit["status"] != "rejected_observed_activity":
                audit["status"] = "rejected_observed_activity"
                audit["disallowed_tool_calls"] = sorted(set(map(str, audit["disallowed_tool_calls"])) | set(map(str, stdout_bad)))
            audit["stdout"] = {k: out[k] for k in ("rows", "types", "tool_calls", "errors", "unknown")}
            refused_unavailable_downgrade(audit, out)
            write_json(run_dir / "stream_audit.json", audit)
            metadata.update(stream_audit_status=audit["status"], observed_tool_calls=audit["observed_tool_calls"],
                            models_requested=audit["models_requested"], tools_sent_to_model=audit["tools_sent_to_model"],
                            reasoning_efforts_requested=audit["reasoning_efforts_requested"])
            write_json(run_dir / "context_check.json", {"findings": audit["context_errors"], "tools_sent_to_model": audit["tools_sent_to_model"],
                                                        "injected_user_messages": audit["injected_user_messages"],
                                                        "system_prompt_sha256": audit["system_prompt_sha256"]})
            final = out["finals"][-1].get("text") if out["finals"] else None
            failed = proc.returncode != 0 or bool(out["errors"])
            if failed or not final:
                self._classify_failure(run_dir, metadata, out)
            if audit["status"] == "rejected_observed_activity":
                status = "rejected_native_tool_activity"
                raise ProtocolError("Native agent used a tool outside its released profile")
            if audit["status"] == "context_violation":
                raise ProtocolError("dsh context check failed (call spent, result not accepted): " + ", ".join(audit["context_errors"]))
            if audit["status"] == "mcp_unavailable" or "MCP" in json.dumps(out["errors"]) and not audit["tools_sent_to_model"]:
                metadata["failure_class"] = "platform_required_mcp_unavailable"
                raise ProtocolError("Required controller MCP server did not connect")
            if failed or not final:
                raise ProtocolError("dsh did not finish an auditable turn")
            (run_dir / "response.txt").write_text(final, encoding="utf8")
            response = final
            if output_schema is not None:
                response = decode_final_json(final, "DeepSeek")
                validate_application_schema(output_schema, response, check_response=True)
                write_json(run_dir / "response.json", response)
            status = "completed"
            capture = {"status": "captured", "path": str(run_dir / "events.jsonl"), "sha256": file_hash(run_dir / "events.jsonl"),
                       "session_logs": metadata["session_logs"], "observed_tools": audit["observed_tool_names"],
                       "complete_trajectory_verified": False,
                       "verification_note": "--json stdout projection + session JSONL log (exact model streams incl. reasoning)."}
            return {"response": response, "call_id": call_id, "usage": usage, "status": status, "audit_directory": str(run_dir),
                    "formal_isolation_verified": False, "rollout_capture": capture, "stream_audit": audit}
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

    def _classify_failure(self, run_dir, metadata, out):
        text = (run_dir / "stderr.txt").read_text(encoding="utf8", errors="replace")
        evidence = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("dsh: reasoning")][-20:]
        evidence += [json.dumps(e) for e in out["errors"]]
        hits = [ln[:400] for ln in evidence if RATE_LIMIT_TEXT.search(ln)]
        if hits:
            metadata.update(failure_class="provider_rate_limit", error_category="provider_rate_limit",
                            provider_rate_limit_evidence=hits[:3])
            raise ProviderRateLimit("Provider rate/usage limit; platform outcome, no automatic retry")
        if any(re.search(r"(?i)content[_ ]?(filter|exists[_ ]risk|risk)|safety", ln) for ln in evidence):
            metadata["failure_class"] = "provider_safety_refusal"
            raise ProtocolError("Provider safety policy blocked the response; platform outcome, no automatic retry")
        if any(re.search(r"\bAUTH\b|MISSING_CREDENTIAL|INVALID_CREDENTIAL|\b401\b", ln) for ln in evidence):
            metadata["failure_class"] = "provider_auth_error"
        metadata["stderr_tail"] = [ln[:300] for ln in evidence[-5:]]
