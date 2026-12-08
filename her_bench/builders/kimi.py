"""Kimi Code builder: a Kimi model inside the Kimi Code CLI (``kimi -p``) with the CLI's default system prompt.

Isolation (post-run audited; not an OS isolation boundary):

* fresh per-run data root ``KIMI_CODE_HOME=<run_dir>/kimi_home`` (``config.toml``, ``tui.toml``, ``mcp.json`` written
  per run; the session ``wire.jsonl`` = exact trajectory lands there and is kept) and fresh home/profile/temp
  directories, so the user's ``~/.kimi-code`` and ``~/.agents`` (skills, agents, ``AGENTS.md``) are never read;
* empty workspace with no ``AGENTS.md``/``KIMI.md``/``CLAUDE.md``/``.git`` in it or any ancestor and no
  ``.kimi-code``/``.agents`` in it;
* tools: ``config.toml`` ``[tools].enabled`` = exactly the controller MCP tools (``mcp__<server>__container_*``), so
  every built-in tool is off; ``mcp.json`` declares only the controller server with the same ``enabledTools``; skills:
  ``--skills-dir <empty dir>``, ``merge_all_available_skills=false``, ``builtin_product_skills=false``; telemetry,
  auto update, cron and file watchers off;
* the agent's default system prompt (no ``SYSTEM.md``, no ``--agent``);
* authentication: ``MOONSHOT_API_KEY`` from the parent environment, named in ``config.toml`` ``api_key_env`` and passed
  only in the CLI child environment (never in ``config.toml``; blanked for the controller MCP child); after the run
  every file of the run directory is scanned for the key.

Post-run audit over the session ``wire.jsonl``: the tool list actually sent to the model, the bound profile, the MCP
discovery, the model and thinking effort requested and every tool call must match the release; otherwise the call is
spent and its result is not accepted. Usage (uncached input / cache read / cache write / output tokens) comes from the
wire ``usage.record`` rows; None if absent. Provider rate/usage limits raise ``ProviderRateLimit``.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

from ..io import ProtocolError, ProviderRateLimit, digest, file_hash, write_json
from ..runtime_contracts import run_process_tree
from ..schema_checks import validate_application_schema
from ._common import (ancestor_context, api_key, base_environment, check_timeout, decode_final_json, fresh_home,
                      keys_in_environment, launcher, mcp_environment, scan_for_secret, schema_instruction)

PROVIDER, ALIAS = "benchmark-moonshot", "benchmark-kimi"
EFFORTS = ("low", "high", "max")  # Kimi K3 thinking efforts
CONTEXT_FILES = ("AGENTS.md", "KIMI.md", "CLAUDE.md", ".git")
CWD_CONTEXT_DIRS = (".kimi-code", ".agents")
RATE_LIMIT_TEXT = re.compile(r"(?i)provider\.rate_limit|rate[ _-]?limit|too many requests|\b429\b|exceeded_current_quota|"
                             r"insufficient[ _]balance|quota")
PROMPT_MAX_CHARS = 24000  # the prompt travels in argv (Windows command line limit 32767)
ROLES = {"builder"}


def _toml_str(s):
    return json.dumps(str(s), ensure_ascii=False)


def render_config_toml(*, model, effort, base_url, enabled_tools, key_env, startup_timeout_ms=60000, tool_timeout_ms=120000):
    lines = [
        "# One run. No credential here: the key comes from env %s (api_key_env)." % key_env,
        "default_model = %s" % _toml_str(ALIAS),
        'default_permission_mode = "auto"',
        "default_plan_mode = false",
        "merge_all_available_skills = false",
        "builtin_product_skills = false",
        "telemetry = false",
        "",
        "[providers.%s]" % PROVIDER,
        'type = "kimi"',
        "base_url = %s" % _toml_str(base_url),
        "api_key_env = %s" % _toml_str(key_env),
        "",
        "[models.%s]" % ALIAS,
        "provider = %s" % _toml_str(PROVIDER),
        "model = %s" % _toml_str(model),
        "max_context_size = 1048576",
        # Same capability tags as the managed K3 entry; without "thinking" the CLI disables thinking.
        'capabilities = ["thinking", "always_thinking", "image_in", "video_in", "tool_use"]',
        "support_efforts = [%s]" % ", ".join(_toml_str(e) for e in EFFORTS),
        "default_effort = %s" % _toml_str(effort),
        "",
        "[thinking]",
        "enabled = true",
        "effort = %s" % _toml_str(effort),
        "",
        "[tools]",
        "enabled = [%s]" % ", ".join(_toml_str(t) for t in enabled_tools),
        "",
        "[mcp]",
        "startup_timeout_ms = %d" % startup_timeout_ms,
        "tool_timeout_ms = %d" % tool_timeout_ms,
        "",
        "[watch]",
        "enabled = false",
        "",
    ]
    return "\n".join(lines)


TUI_TOML = "[upgrade]\nauto_install = false\n\n[notifications]\nenabled = false\n"


def mcp_json(mcp_servers, *, startup_timeout_ms=60000, tool_timeout_ms=120000, environ=None):
    out = {}
    for name, spec in sorted(mcp_servers.items()):
        out[name] = {"command": spec["command"], "args": list(spec.get("args", [])),
                     "env": mcp_environment(spec, environ),
                     "enabledTools": list(spec.get("enabled_tools", [])), "startupTimeoutMs": startup_timeout_ms,
                     "toolTimeoutMs": int(spec.get("tool_timeout_sec", tool_timeout_ms / 1000) * 1000)}
    return {"mcpServers": out}


def child_environment(*, os_home, kimi_home, tmp, key, key_env="MOONSHOT_API_KEY", environ=None):
    """Minimal environment for the CLI child: fresh home, no inherited provider variables, the key under key_env."""
    env = base_environment(environ)
    fresh_home(env, os_home, tmp)
    env.update(KIMI_CODE_HOME=str(kimi_home), KIMI_DISABLE_TELEMETRY="1", KIMI_CODE_NO_AUTO_UPDATE="1",
               KIMI_CODE_BUILTIN_PRODUCT_SKILLS="0", KIMI_DISABLE_CRON="1", KIMI_CODE_WATCH="0", NO_COLOR="1", CI="1")
    if key is not None:
        env[key_env] = key
    return env


def parse_stdout(text):
    """stream-json stdout of `kimi -p`: OpenAI-style assistant/tool messages plus role=meta rows."""
    rows, unknown = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            unknown.append(line[:200])
    calls, results, finals, metas, errors = [], [], [], [], []
    for r in rows:
        role = r.get("role")
        if role == "assistant":
            for c in r.get("tool_calls") or []:
                calls.append({"id": c.get("id"), "name": (c.get("function") or {}).get("name")})
            if isinstance(r.get("content"), str) and not r.get("tool_calls"):
                finals.append(r["content"])
        elif role == "tool":
            results.append(r.get("tool_call_id"))
        elif role == "meta":
            metas.append(r)
        elif r.get("type") == "error":
            errors.append(r)
        else:
            unknown.append(json.dumps(r)[:200])
    return {"rows": len(rows), "tool_calls": calls, "tool_result_ids": results, "final_texts": finals,
            "meta": metas, "errors": errors, "unknown": unknown}


def session_wires(kimi_home):
    return sorted(Path(kimi_home).glob("sessions/*/*/agents/*/wire.jsonl"))


def parse_wire(path):
    recs = []
    for line in Path(path).read_text(encoding="utf8", errors="replace").splitlines():
        if line.strip():
            try:
                recs.append(json.loads(line))
            except ValueError:
                recs.append({"type": "__unparsed__"})
    return recs


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def usage_from_wires(wires):
    """Sum of usage.record rows (all agents); fallback: step.end usage. Returns ledger usage or None (never 0-filled)."""
    def add(tot, u):
        got = False
        for src, dst in (("inputOther", "input_tokens"), ("inputCacheRead", "cached_input_tokens"),
                         ("inputCacheCreation", "cache_write_input_tokens"), ("output", "output_tokens")):
            if _num(u.get(src)):
                tot[dst] = tot.get(dst, 0) + int(u[src])
                got = True
        return got
    total, n = {}, 0
    for recs in wires:
        for r in recs:
            if r.get("type") == "usage.record" and isinstance(r.get("usage"), dict):
                n += add(total, r["usage"])
    source = "usage.record"
    if not n:
        source = "step.end"
        for recs in wires:
            for r in recs:
                ev = r.get("event") or {}
                if r.get("type") == "context.append_loop_event" and ev.get("type") == "step.end" and isinstance(ev.get("usage"), dict):
                    n += add(total, ev["usage"])
    return (total or None), (source if n else None), n


def audit_wires(main_recs, all_recs, *, allowed_tools, mcp_server, expected_model, real_home, expected_effort=None):
    """Post-run audit over the exact session event log. Not pre-execution enforcement or OS isolation."""
    errors, context_errors, warnings = [], [], []
    allowed = set(allowed_tools)
    binds = [r for r in main_recs if r.get("type") == "profile.bind"]
    snaps = [r for r in all_recs if r.get("type") == "llm.tools_snapshot"]
    reqs = [r for r in all_recs if r.get("type") == "llm.request"]
    disc = [r for r in all_recs if r.get("type") == "mcp.tools_discovered" and r.get("serverName") == mcp_server]
    other_disc = sorted({r.get("serverName") for r in all_recs if r.get("type") == "mcp.tools_discovered"} - {mcp_server})
    calls = [(r.get("event") or {}) for r in all_recs
             if r.get("type") == "context.append_loop_event" and (r.get("event") or {}).get("type") == "tool.call"]
    results = [(r.get("event") or {}) for r in all_recs
               if r.get("type") == "context.append_loop_event" and (r.get("event") or {}).get("type") == "tool.result"]
    agent_ids = sorted({r.get("agentId") for r in all_recs if r.get("agentId")})
    if len(binds) != 1:
        errors.append("missing_or_ambiguous_profile_bind")
    if not snaps:
        errors.append("missing_tools_snapshot")
    if not reqs:
        errors.append("missing_llm_request")
    exposed = sorted({t.get("name") for s in snaps for t in (s.get("tools") or [])})
    active = sorted({n for b in binds for n in (b.get("activeToolNames") or [])})
    if set(exposed) - allowed:
        context_errors.append("tools_sent_to_model_exceed_release:" + ",".join(sorted(set(exposed) - allowed)))
    # profile.bind.activeToolNames is the agent PROFILE's declaration (observed offline: the full built-in list plus
    # "mcp__*") before the global [tools].enabled filter; the tools actually sent are in llm.tools_snapshot.
    md = sorted({p for b in binds for p in (b.get("agentsMdPaths") or [])})
    if md:
        context_errors.append("instruction_files_loaded:" + ",".join(md))
    sys_prompts = [b.get("systemPrompt") for b in binds if isinstance(b.get("systemPrompt"), str)]
    for sp in sys_prompts:
        if real_home and real_home.lower() in sp.lower().replace("\\\\", "\\"):
            context_errors.append("system_prompt_mentions_real_user_home")
        if "SKILL.md" in sp:
            context_errors.append("system_prompt_mentions_skill_files")
    if other_disc:
        context_errors.append("other_mcp_servers_connected:" + ",".join(other_disc))
    if len(agent_ids) > 1:
        warnings.append("multiple_agents_in_session:" + ",".join(agent_ids))
    mcp_ok = bool(disc) and set(n for d in disc for n in (d.get("enabledNames") or [])) >= {
        t.split("__", 2)[2] for t in allowed if t.startswith("mcp__%s__" % mcp_server)}
    models = sorted({r.get("model") for r in reqs if r.get("model")})
    if reqs and models != [expected_model]:
        errors.append("unexpected_model_requested:" + ",".join(map(str, models)))
    efforts = sorted({str(r.get("thinkingEffort")) for r in reqs})
    if expected_effort is not None and reqs and efforts != [expected_effort]:
        errors.append("unexpected_thinking_effort:" + ",".join(efforts))
    bad_calls = [c.get("name") for c in calls if c.get("name") not in allowed]
    call_ids = sorted(str(c.get("toolCallId")) for c in calls)
    result_ids = sorted(str(r.get("toolCallId")) for r in results)
    if call_ids != result_ids:
        warnings.append("tool_call_result_mismatch")
    if any(r.get("type") == "__unparsed__" for r in all_recs):
        warnings.append("unparsed_wire_lines")
    status = ("rejected_observed_activity" if bad_calls else
              "context_violation" if context_errors else
              "mcp_unavailable" if not mcp_ok else
              "incomplete" if errors else "admissible")
    return {"version": "kimi-wire-admissibility-1", "status": status, "errors": errors, "context_errors": context_errors,
            "warnings": warnings, "tools_sent_to_model": exposed, "profile_declared_tools": active, "agents_md_paths": md,
            "mcp_server_discovered": bool(disc), "mcp_enabled_names": sorted({n for d in disc for n in (d.get("enabledNames") or [])}),
            "models_requested": models,
            "thinking_efforts_requested": efforts,
            "providers_requested": sorted({str(r.get("provider")) for r in reqs}),
            "system_prompt_sha256": [digest(sp) for sp in sys_prompts], "observed_tool_calls": len(calls),
            "observed_tool_names": sorted({c.get("name") for c in calls}), "disallowed_tool_calls": bad_calls,
            "formal_isolation_verified": False,
            "pre_execution_enforcement": "config.toml [tools].enabled allowlist (enforced again before execution by the CLI); post-run audit"}


class KimiBuilderRunner:
    """Kimi Code CLI (``kimi -p --output-format stream-json``) as a native builder; ``run`` returns the same record as
    ``ClaudeNativeRunner.run``."""

    KEY_LABEL = "MOONSHOT-KEY"

    def __init__(self, *, binary, model, reasoning_effort, ledger, audit_root, timeout_seconds=900,
                 tool_profile="bounded_mcp", mcp_servers=None, permission_profile=None,
                 system_prompt=None, config=None, base_url=None, environ=None):
        if config is None:
            raise ProtocolError("Kimi builder needs its agent config")
        self.cfg = config
        if model != config["model"] or reasoning_effort != config["effort"]:
            raise ProtocolError("Kimi runner model/effort must match the agent config")
        if reasoning_effort not in EFFORTS:
            raise ProtocolError("Kimi K3 effort must be one of %s" % (EFFORTS,))
        if system_prompt:
            raise ProtocolError("Kimi builder keeps the agent's own default system prompt")
        if tool_profile != "bounded_mcp" or not mcp_servers:
            raise ProtocolError("Kimi builder supports only the bounded MCP profile")
        check_timeout(timeout_seconds)
        self.binary = Path(binary).resolve()
        if not self.binary.is_file():
            raise ProtocolError("Kimi CLI entry not found: %s" % binary)
        self.model, self.effort = model, reasoning_effort
        self.reasoning_effort = reasoning_effort
        self.ledger, self.audit_root, self.timeout = ledger, Path(audit_root).resolve(), timeout_seconds
        self.mcp_servers = {k: dict(v) for k, v in mcp_servers.items()}
        self.permission_profile = permission_profile  # recorded only: no host tools
        self.base_url = base_url or config["base_url"]
        self.key_env = config["api_key_env"]
        self.environ = environ
        self.tool_profile = tool_profile

    def allowed_tools(self):
        return ["mcp__%s__%s" % (server, tool) for server, spec in sorted(self.mcp_servers.items())
                for tool in spec.get("enabled_tools", [])]

    def command(self, prompt, skills_dir):
        return launcher(self.binary, self.environ) + [
            "-p", prompt, "--output-format", "stream-json", "-m", ALIAS, "--skills-dir", str(skills_dir)]

    def prepare_home(self, run_dir):
        kimi_home, os_home, tmp, skills = (run_dir / "kimi_home", run_dir / "os_home", run_dir / "tmp", run_dir / "empty_skills")
        for d in (kimi_home, skills):
            d.mkdir(parents=True)
        (kimi_home / "config.toml").write_text(render_config_toml(model=self.model, effort=self.effort, base_url=self.base_url,
                                                                  enabled_tools=self.allowed_tools(), key_env=self.key_env),
                                               encoding="utf8", newline="\n")
        (kimi_home / "tui.toml").write_text(TUI_TOML, encoding="utf8", newline="\n")
        write_json(kimi_home / "mcp.json", mcp_json(self.mcp_servers, environ=self.environ))
        return kimi_home, os_home, tmp, skills

    def _launch(self, args, *, cwd, env, run_dir, timeout):
        with (run_dir / "events.jsonl").open("wb") as out, (run_dir / "stderr.txt").open("wb") as err:
            return run_process_tree(args, input=b"", cwd=cwd, env=env, stdout=out, stderr=err, timeout=timeout)

    def run(self, *, workspace, prompt, output_schema=None, role="builder", images=None, timeout_seconds=None):
        if role not in ROLES:
            raise ProtocolError("Kimi runner is a builder agent only")
        if images:
            raise ProtocolError("Image input is not released to the Kimi builder")
        workspace = Path(workspace).resolve(strict=True)
        if not workspace.is_dir() or any(workspace.iterdir()) or not isinstance(prompt, str) or not prompt.strip():
            raise ProtocolError("Kimi run needs a fresh empty workspace and a prompt")
        hit = ancestor_context(workspace, CONTEXT_FILES, CWD_CONTEXT_DIRS)
        if hit:
            raise ProtocolError("Workspace or an ancestor holds a project context file: " + hit)
        timeout = check_timeout(self.timeout if timeout_seconds is None else min(self.timeout, timeout_seconds))
        full_prompt = prompt
        if output_schema is not None:
            validate_application_schema(output_schema)
            full_prompt += schema_instruction(output_schema)
        if len(full_prompt) > PROMPT_MAX_CHARS:
            raise ProtocolError("Prompt too long for the argv channel")
        run_dir = self.audit_root / ("native-" + uuid.uuid4().hex)
        run_dir.mkdir(parents=True)
        kimi_home, os_home, tmp, skills = self.prepare_home(run_dir)
        if output_schema is not None:
            write_json(run_dir / "schema.json", output_schema)
        args = self.command(full_prompt, skills)
        request = {"prompt": prompt, "workspace": str(workspace), "output_schema": output_schema, "images": []}
        write_json(run_dir / "request.json", request)
        allowed = self.allowed_tools()
        invocation = {"args": args, "binary_sha256": file_hash(self.binary), "cli_package": self.cfg["cli"]["package"],
                      "cli_version_documented": self.cfg["cli"]["version"], "config_hash": digest(args),
                      "config_toml_sha256": file_hash(kimi_home / "config.toml"),
                      "mcp_json_sha256": file_hash(kimi_home / "mcp.json"), "base_url": self.base_url,
                      "model": self.model, "effort": self.effort, "tool_profile": self.tool_profile, "allowed_tools": allowed,
                      "mcp_servers_configured": sorted(self.mcp_servers), "permission_profile_requested": self.permission_profile,
                      "system_prompt_mode": "kimi_code_default",
                      "credential_channel": "env %s (api_key_env) in the CLI child only" % self.key_env,
                      "bare_model_equivalence": False, "session_policy": "fresh KIMI_CODE_HOME per call; wire.jsonl is the exact trajectory",
                      "formal_isolation_verified": False, "workspace_is_security_boundary": False,
                      "caveat": "Built-in tools removed by the [tools].enabled allowlist; not OS read isolation."}
        write_json(run_dir / "invocation.json", invocation)
        call_id = self.ledger.reserve(role=role, model=self.model, effort=self.effort,
                                      request_hash=digest(request), artifact_directory=str(run_dir))
        start, status, usage, key = time.monotonic(), "failed", None, None
        metadata = dict(invocation, transport="kimi_code_native_agent", automatic_outer_retry=False,
                        usage_convention="input_tokens excludes cached_input_tokens (Kimi CLI inputOther)")
        try:
            try:
                key = api_key(self.key_env, self.environ)
                env = child_environment(os_home=os_home, kimi_home=kimi_home, tmp=tmp, key=key, key_env=self.key_env,
                                        environ=self.environ)
                metadata["environment_keys"] = sorted(env)
                metadata["credential_variables"] = keys_in_environment(env)
                try:
                    proc = self._launch(args, cwd=workspace, env=env, run_dir=run_dir, timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    status = "timeout"
                    raise ProtocolError("Kimi CLI timed out; process tree terminated, no automatic retry") from exc
            finally:
                env = None
            metadata["exit_code"] = proc.returncode
            out = parse_stdout((run_dir / "events.jsonl").read_text(encoding="utf8", errors="replace"))
            wire_paths = session_wires(kimi_home)
            wires = {p: parse_wire(p) for p in wire_paths}
            main = [w for p, w in wires.items() if p.parent.name == "main"]
            all_recs = [r for w in wires.values() for r in w]
            usage, usage_source, usage_rows = usage_from_wires(list(wires.values()))
            metadata.update(usage_source=usage_source, usage_rows=usage_rows,
                            wire_files=[{"path": p.relative_to(run_dir).as_posix(), "sha256": file_hash(p)} for p in wire_paths])
            real_home = (self.environ or os.environ).get("USERPROFILE") or (self.environ or os.environ).get("HOME") or str(Path.home())
            audit = audit_wires(main[0] if len(main) == 1 else [], all_recs, allowed_tools=allowed,
                                mcp_server=next(iter(sorted(self.mcp_servers))), expected_model=self.model, real_home=real_home,
                                expected_effort=self.effort)
            if len(main) != 1:
                # No session event log: the CLI did not start a session (crash/config error), not an MCP verdict.
                audit["errors"].append("main_wire_missing_or_ambiguous:%d" % len(main))
                if audit["status"] in ("admissible", "mcp_unavailable"):
                    audit["status"] = "incomplete"
            stdout_bad = [c["name"] for c in out["tool_calls"] if c["name"] not in set(allowed)]
            if stdout_bad and audit["status"] != "rejected_observed_activity":
                audit["status"] = "rejected_observed_activity"
                audit["disallowed_tool_calls"] = sorted(set(audit["disallowed_tool_calls"]) | set(stdout_bad))
            audit["stdout"] = {k: out[k] for k in ("rows", "tool_calls", "errors", "unknown")}
            audit["retries"] = [m for m in out["meta"] if m.get("type") == "turn.step.retrying"]
            write_json(run_dir / "stream_audit.json", audit)
            metadata.update(stream_audit_status=audit["status"], observed_tool_calls=audit["observed_tool_calls"],
                            models_requested=audit["models_requested"], tools_sent_to_model=audit["tools_sent_to_model"],
                            thinking_efforts_requested=audit["thinking_efforts_requested"], retries=len(audit["retries"]))
            write_json(run_dir / "context_check.json", {"findings": audit["context_errors"], "agents_md_paths": audit["agents_md_paths"],
                                                        "tools_sent_to_model": audit["tools_sent_to_model"],
                                                        "system_prompt_sha256": audit["system_prompt_sha256"]})
            failed = proc.returncode != 0 or bool(out["errors"])
            if failed or not out["final_texts"]:
                self._classify_failure(run_dir, metadata, out)
            if audit["status"] == "rejected_observed_activity":
                status = "rejected_native_tool_activity"
                raise ProtocolError("Native agent used a tool outside its released profile")
            if audit["status"] == "context_violation":
                raise ProtocolError("Kimi context check failed (call spent, result not accepted): " + ", ".join(audit["context_errors"]))
            if audit["status"] == "mcp_unavailable":
                metadata["failure_class"] = "platform_required_mcp_unavailable"
                raise ProtocolError("Required controller MCP server did not connect")
            if failed or not out["final_texts"]:
                raise ProtocolError("Kimi CLI did not finish an auditable turn")
            final = out["final_texts"][-1]
            (run_dir / "response.txt").write_text(final, encoding="utf8")
            response = final
            if output_schema is not None:
                response = decode_final_json(final, "Kimi")
                validate_application_schema(output_schema, response, check_response=True)
                write_json(run_dir / "response.json", response)
            status = "completed"
            capture = {"status": "captured", "path": str(run_dir / "events.jsonl"), "sha256": file_hash(run_dir / "events.jsonl"),
                       "wire_files": metadata["wire_files"], "observed_tools": audit["observed_tool_names"],
                       "complete_trajectory_verified": False,
                       "verification_note": "stream-json stdout + session wire.jsonl; thinking text is only in wire.jsonl."}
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
        evidence = [ln for ln in text.splitlines() if ln.strip()][-20:]
        evidence += [json.dumps(e) for e in out["errors"]]
        hits = [ln[:400] for ln in evidence if RATE_LIMIT_TEXT.search(ln)]
        retry_429 = [m for m in out["meta"] if m.get("type") == "turn.step.retrying" and m.get("status_code") == 429]
        if hits or retry_429:
            metadata.update(failure_class="provider_rate_limit", error_category="provider_rate_limit",
                            provider_rate_limit_evidence=(hits or [json.dumps(retry_429[-1])])[:3])
            raise ProviderRateLimit("Provider rate/usage limit (HTTP 429); platform outcome, no automatic retry")
        if any("provider.filtered" in ln for ln in evidence):
            metadata["failure_class"] = "provider_safety_refusal"
            raise ProtocolError("Provider safety policy blocked the response; platform outcome, no automatic retry")
        if any("provider.auth_error" in ln for ln in evidence):
            metadata["failure_class"] = "provider_auth_error"
        metadata["stderr_tail"] = [ln[:300] for ln in evidence[-5:]]
