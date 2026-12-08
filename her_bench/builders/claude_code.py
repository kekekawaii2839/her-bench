"""Claude Code builder: a Claude model inside the Claude Code CLI with Claude Code's default system prompt.

Isolation (post-run audited; not an OS isolation boundary):

* no ``--system-prompt``: the CLI's own default agent system prompt is used;
* ``--tools ""`` plus only the controller MCP container tools (``--mcp-config``, ``--strict-mcp-config``,
  ``--allowedTools``), ``--setting-sources ""``, no slash commands, ``--no-session-persistence``;
* fresh per-run ``CLAUDE_CONFIG_DIR`` and fresh home/profile/temp directories, a minimal inherited environment
  (no ``CLAUDE*``/``ANTHROPIC*``/other provider variables), telemetry and auto-update off;
* the workspace is a fresh empty directory with no ``AGENTS.md``/``CLAUDE.md`` in it or any ancestor;
* authentication: ``ANTHROPIC_API_KEY`` from the parent environment, passed only to the CLI child (the controller MCP
  child gets it blanked); the audit requires the init event's ``apiKeySource`` not to be a login source and no
  credentials file in the fresh config directory; after the run every file of the run directory is scanned for the
  key (found -> scrubbed, call not accepted).

The stream-json transcript on stdout is the exact trajectory. The post-run stream audit applies the
refused-unavailable-tool rule (``admissibility.assess``).
"""
from __future__ import annotations

import contextlib
import re
import subprocess
import time
import uuid
from pathlib import Path

from .. import claude_transport as ct
from ..claude_transport import ClaudeNativeRunner
from ..io import ProtocolError, ProviderRateLimit, digest, file_hash, write_json
from ..runtime_contracts import run_process_tree
from ..schema_checks import validate_application_schema
from . import admissibility
from ._common import (api_key, base_environment, check_timeout, fresh_home, keys_in_environment, launcher,
                      mcp_environment, scan_for_secret)

ROLES = {"builder"}
OUTPUT_TOOL = ct.OUTPUT_TOOL
# Outbound traffic switches that do not change the agent's prompt or tools.
BASIC_SWITCHES = ("DISABLE_TELEMETRY", "DISABLE_ERROR_REPORTING", "DISABLE_AUTOUPDATER", "DISABLE_BUG_COMMAND",
                  "CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY", "CLAUDE_CODE_DISABLE_TERMINAL_TITLE")
# apiKeySource values that indicate a login-based credential instead of the API key.
LOGIN_KEY_SOURCES = re.compile(r"(?i)login|oauth|claude\.ai|console|keychain|subscription")


def strip_system_prompt(args):
    out, i = [], 0
    while i < len(args):
        if args[i] == "--system-prompt":
            i += 2
            continue
        out.append(args[i])
        i += 1
    if "--system-prompt" in out or "--append-system-prompt" in out:
        raise ProtocolError("system prompt override still present")
    return out


def login_check(parsed, config_dir, *, allowed_sources=None):
    """No login credentials may be used: init.apiKeySource must not be a login source and the fresh config directory
    must not hold a credentials file after the run."""
    errors = []
    src = (parsed.get("init") or {}).get("apiKeySource")
    if isinstance(src, str) and LOGIN_KEY_SOURCES.search(src):
        errors.append("cli_used_login_key_source:" + src)
    if allowed_sources is not None and src not in allowed_sources:
        errors.append("unexpected_api_key_source:" + str(src))
    for name in (".credentials.json", "credentials.json"):
        if (Path(config_dir) / name).exists():
            errors.append("credentials_file_in_fresh_config_dir")
    return {"apiKeySource": src, "errors": errors}


class ClaudeCodeBuilderRunner(ClaudeNativeRunner):
    """Claude Code with its default system prompt and only the controller MCP tools; ``run`` returns the same record
    as ``ClaudeNativeRunner.run``."""

    TRANSPORT = "claude_code_native_agent"
    KEY_LABEL = "ANTHROPIC-KEY"

    def __init__(self, *, binary, model, reasoning_effort, ledger, audit_root, timeout_seconds=900,
                 tool_profile="bounded_mcp", mcp_servers=None, permission_profile=None,
                 system_prompt=None, config=None, environ=None):
        if config is None:
            raise ProtocolError("Claude Code builder needs its agent config")
        if system_prompt:
            raise ProtocolError("Claude Code builder keeps the CLI's default system prompt")
        if tool_profile != "bounded_mcp" or not mcp_servers:
            raise ProtocolError("Claude Code builder supports only the bounded MCP profile")
        self._check_model(config, model, reasoning_effort)
        super().__init__(binary=binary, model=model, reasoning_effort=reasoning_effort, ledger=ledger,
                         audit_root=audit_root, timeout_seconds=timeout_seconds, tool_profile=tool_profile,
                         mcp_servers=mcp_servers, permission_profile=permission_profile,
                         system_prompt=None)
        self.cfg, self.environ = config, environ

    @staticmethod
    def _check_model(cfg, model, effort):
        if model != cfg["model"] or effort != cfg["effort"]:
            raise ProtocolError("Builder model/effort must match the agent config")

    # ------------------------------------------------------------ command and environments
    def command(self, mcp_config_path=None, output_schema=None):
        args = strip_system_prompt(super().command(mcp_config_path, output_schema))
        return launcher(self.binary, self.environ) + args[1:]

    def mcp_config(self):
        return {"mcpServers": {name: {"type": "stdio", "command": spec["command"], "args": spec.get("args", []),
                                      "env": mcp_environment(spec, self.environ)}
                               for name, spec in self.mcp_servers.items()}}

    def cli_environment(self, run_dir, key):
        env = base_environment(self.environ)
        fresh_home(env, Path(run_dir) / "cc_home", Path(run_dir) / "tmp")
        config_dir = Path(run_dir) / "cc_config"
        config_dir.mkdir(parents=True, exist_ok=True)
        env.update(CLAUDE_CONFIG_DIR=str(config_dir), ANTHROPIC_API_KEY=key, NO_COLOR="1")
        env.update({k: "1" for k in BASIC_SWITCHES})
        return env

    @contextlib.contextmanager
    def _session(self, run_dir, state, metadata):
        key = api_key(self.cfg["api_key_env"], self.environ)
        state["secrets"] = [key]
        state["config_dir"] = Path(run_dir) / "cc_config"
        metadata["credential_channel"] = "env %s in the CLI child only" % self.cfg["api_key_env"]
        yield self.cli_environment(run_dir, key)

    def _post_run(self, run_dir, parsed, allowed, metadata, state):
        """Extra audit errors and an optional usage override."""
        check = login_check(parsed, state["config_dir"])
        metadata["api_key_source"] = check["apiKeySource"]
        return check["errors"], None

    def _classify_failure(self, run_dir, metadata, parsed, result, state):
        if result.get("api_error_status") == 429:
            metadata.update(failure_class="provider_rate_limit", error_category="provider_rate_limit",
                            provider_message=str(result.get("result"))[:200])
            raise ProviderRateLimit("Provider rate limit (HTTP 429); platform outcome, no automatic retry")

    def _invocation_extra(self):
        return {"cli_package": self.cfg["cli"]["package"], "cli_version_documented": self.cfg["cli"]["version"],
                "system_prompt_mode": "claude_code_default"}

    def _model_for_ledger(self):
        return self.model

    # ------------------------------------------------------------ run
    def run(self, *, workspace, prompt, output_schema=None, role="builder", images=None, timeout_seconds=None):
        if role not in ROLES:
            raise ProtocolError("Builder runner is a builder agent only")
        if images:
            raise ProtocolError("Image input is not released to the builder")
        workspace = Path(workspace).resolve(strict=True)
        if not workspace.is_dir() or not isinstance(prompt, str) or not prompt.strip():
            raise ProtocolError("Native run needs fresh released workspace and prompt")
        for folder in (workspace, *workspace.parents):
            if any((folder / name).exists() for name in ct.CONTEXT_FILES):
                raise ProtocolError("Workspace or an ancestor holds a project context file: " + str(folder))
        timeout = check_timeout(self.timeout if timeout_seconds is None else min(self.timeout, timeout_seconds))
        run_dir = self.audit_root / ("native-" + uuid.uuid4().hex)
        run_dir.mkdir(parents=True)
        full_prompt = prompt
        if output_schema is not None:
            validate_application_schema(output_schema)
            write_json(run_dir / "schema.json", output_schema)
            full_prompt += "\n\nReturn the final answer through the structured output channel."
        mcp_path = run_dir / "mcp_config.json"
        write_json(mcp_path, self.mcp_config())
        args = self.command(mcp_path, output_schema)
        request = {"prompt": prompt, "workspace": str(workspace), "output_schema": output_schema, "images": []}
        write_json(run_dir / "request.json", request)
        allowed = self.allowed_tools() + ([OUTPUT_TOOL] if output_schema is not None else [])
        invocation = {"args": args, "binary_sha256": file_hash(self.binary), "config_hash": digest(args),
                      "tool_profile": self.tool_profile, "allowed_tools": allowed,
                      "mcp_servers_configured": sorted(self.mcp_servers), "model": self.model, "effort": self.effort,
                      "bare_model_equivalence": False,
                      "session_policy": "fresh CLAUDE_CONFIG_DIR and home per call; events.jsonl is the exact trajectory",
                      "formal_isolation_verified": False, "workspace_is_security_boundary": False,
                      "caveat": "Built-in tools removed at launch; post-run audit; not OS isolation.",
                      **self._invocation_extra()}
        write_json(run_dir / "invocation.json", invocation)
        call_id = self.ledger.reserve(role=role, model=self._model_for_ledger(), effort=self.effort,
                                      request_hash=digest(request), artifact_directory=str(run_dir))
        start, status, usage = time.monotonic(), "failed", None
        state = {"secrets": []}
        metadata = dict(invocation, transport=self.TRANSPORT, automatic_outer_retry=False)
        try:
            with self._session(run_dir, state, metadata) as env:
                metadata["environment_keys"] = sorted(env)
                metadata["credential_variables"] = keys_in_environment(env)
                try:
                    with (run_dir / "events.jsonl").open("wb") as out, (run_dir / "stderr.txt").open("wb") as err:
                        proc = run_process_tree(args, input=ct.user_message(full_prompt, []).encode("utf8"),
                                                cwd=workspace, env=env, stdout=out, stderr=err, timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    status = "timeout"
                    raise ProtocolError("Claude Code timed out; process tree terminated, no automatic retry") from exc
                finally:
                    env = None
            metadata["exit_code"] = proc.returncode
            parsed = ct.parse_stream((run_dir / "events.jsonl").read_text(encoding="utf8", errors="replace"))
            usage = ct.usage_of(parsed["result"])
            stream_audit = admissibility.assess(parsed, allowed_tools=allowed)
            write_json(run_dir / "stream_audit.json", stream_audit)
            extra_errors, usage_override = self._post_run(run_dir, parsed, allowed, metadata, state)
            if usage_override is not None:
                metadata["cli_reported_usage"] = usage
                usage = usage_override
            metadata.update(context_inventory=ct.context_inventory(parsed["init"]), stream_audit_status=stream_audit["status"],
                            session_ids=parsed["session_ids"], num_turns=(parsed["result"] or {}).get("num_turns"),
                            observed_tool_calls=len(parsed["tool_uses"]), audit_errors=extra_errors)
            result = parsed["result"] or {}
            self._classify_failure(run_dir, metadata, parsed, result, state)
            if stream_audit["status"] == "rejected_observed_activity":
                status = "rejected_native_tool_activity"
                raise ProtocolError("Native agent used a tool outside its released profile")
            if any(e.startswith("mcp_server_not_connected") for e in stream_audit["errors"]):
                metadata["failure_class"] = "platform_required_mcp_unavailable"
                raise ProtocolError("Required controller MCP server did not connect")
            if extra_errors:
                raise ProtocolError("Run audit failed (call spent, result not accepted): " + ", ".join(extra_errors)[:400])
            refusal = ct.provider_refusal(parsed)
            if refusal is not None:
                metadata.update(failure_class="provider_safety_refusal", refusal=refusal)
                raise ProtocolError("Provider safeguard refused the request; platform outcome, no automatic retry")
            if proc.returncode or result.get("is_error") or result.get("subtype") != "success" or not isinstance(result.get("result"), str):
                raise ProtocolError("Claude Code did not finish an auditable turn")
            final = result["result"]
            (run_dir / "response.txt").write_text(final, encoding="utf8")
            response = final
            if output_schema is not None:
                response = ct.structured_response(parsed)
                validate_application_schema(output_schema, response, check_response=True)
                write_json(run_dir / "response.json", response)
            status = "completed"
            capture = {"status": "captured", "path": str(run_dir / "events.jsonl"), "sha256": file_hash(run_dir / "events.jsonl"),
                       "row_count": len(parsed["events"]), "observed_tools": [t["name"] for t in parsed["tool_uses"]],
                       "complete_trajectory_verified": False,
                       "verification_note": "Exact stream-json transcript; evidence coverage requires review."}
            capture.update(state.get("capture_extra") or {})
            return {"response": response, "call_id": call_id, "usage": usage, "status": status,
                    "audit_directory": str(run_dir), "formal_isolation_verified": False, "rollout_capture": capture,
                    "stream_audit": stream_audit}
        except Exception as exc:
            metadata["error_type"] = type(exc).__name__
            metadata["error"] = str(exc)[:500]
            raise
        finally:
            for stop in state.get("cleanup", []):
                try:
                    stop()
                except Exception as exc:  # noqa: BLE001  cleanup must not hide the primary outcome
                    metadata.setdefault("cleanup_errors", []).append("%s: %s" % (type(exc).__name__, str(exc)[:200]))
            elapsed = time.monotonic() - start
            secrets = [s for s in state.get("secrets", []) if s]
            leaked = []
            for s in secrets:
                leaked += scan_for_secret(run_dir, s, self.KEY_LABEL)
            state["secrets"] = secrets = None
            if leaked:
                metadata["secret_found_and_scrubbed_in"] = sorted(set(leaked))
                status = "failed" if status == "completed" else status
            write_json(run_dir / "key_scan.json", {"scanned": True, "files_with_key": sorted(set(leaked))})
            write_json(run_dir / "result.json", {"call_id": call_id, "status": status, "usage": usage, "wall_seconds": elapsed, **metadata})
            self.ledger.finish(call_id, status=status, wall_seconds=elapsed, usage=usage, metadata=metadata)
            if leaked:
                raise ProtocolError("API key found in a written file (scrubbed); result not accepted")
