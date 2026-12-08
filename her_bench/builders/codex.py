"""Codex builder: an OpenAI model inside the Codex CLI (``codex exec``) with Codex's default base instructions.

Host profile (post-run audited; not an OS isolation boundary): empty cwd, read-only host permission profile, only the
controller MCP container tools (reached through code mode), ``--ignore-user-config``, ``--ignore-rules``, project
docs off, web search off, no hooks, plus

* a fresh per-run ``CODEX_HOME`` (sessions are written there and the exact rollout of the run is copied, redacted, into
  the run directory);
* ``include_apply_patch_tool=false`` and a post-run rollout check: any ``apply_patch`` call rejects the run (the
  built-in patch tool acts on the host and cannot reach the container);
* a skill denylist of every ``SKILL.md`` the CLI could discover at run time, plus a post-run rollout check that no
  skills catalogue reached the model;
* authentication: ``OPENAI_API_KEY`` from the parent environment is passed to the CLI child only, as ``CODEX_API_KEY``
  (the API-key channel of ``codex exec``); no login is performed and no ``auth.json`` is written. After the run every
  file of the run directory is scanned for the key (found -> scrubbed, call not accepted);
* provider usage/rate-limit failures are tagged ``provider_rate_limit``.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

from ..io import ProtocolError, digest, file_hash, parse_json, read_json, write_json
from ..native_codex import NativeCodexRunner, capture_session_rollout
from ..runtime_contracts import run_process_tree
from ._common import api_key, base_environment, check_timeout, keys_in_environment, launcher, scan_for_secret

RATE_LIMIT_TEXT = re.compile(r"(?i)usage[ _-]?limit|rate[ _-]?limit|too many requests|\b429\b|quota|insufficient_quota")
ROLES = {"builder"}
APPLY_PATCH_NOTE = (" Do NOT call apply_patch (tools.apply_patch) or any built-in file-editing tool: it acts on the host, cannot"
                    " reach the container, and any apply_patch call makes this whole run rejected. Read and write files under"
                    " /work only through mcp__mrhbench__container_exec (and the other mcp__mrhbench__container_* tools).")


def skill_denylist(roots):
    """Every SKILL.md found at run time under the given skill roots."""
    paths = []
    for root in roots:
        root = Path(root)
        if root.is_dir():
            for f in root.rglob("SKILL.md"):
                if len(f.relative_to(root).parts) <= 4:
                    paths.append(f.resolve().as_posix())
    return sorted(set(paths))


def skills_setting(paths):
    return "skills.config=[" + ",".join("{path = %s, enabled = false}" % json.dumps(p, ensure_ascii=False) for p in paths) + "]"


def rollout_context_findings(run_dir):
    """Post-run check on the exact rollout: no skills catalogue in the model context, no apply_patch call."""
    rollout = Path(run_dir) / "session_rollout.redacted.jsonl"
    if not rollout.is_file():
        return ["rollout_missing"]
    found = []
    for line in rollout.read_text(encoding="utf8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        p = r.get("payload") or {}
        if r.get("type") == "response_item" and p.get("type") == "message" and p.get("role") in ("developer", "system", "user"):
            if "<skills_instructions>" in json.dumps(p.get("content")):
                found.append("skills_catalogue_in_context")
        if r.get("type") == "response_item" and p.get("type") in ("custom_tool_call", "function_call") and (
                "apply_patch" in str(p.get("name")) or "tools.apply_patch" in str(p.get("input") or p.get("arguments") or "")):
            found.append("apply_patch_call")
    return found


def rate_limit_evidence(run_dir):
    hits = []
    for name in ("events.jsonl", "stderr.txt"):
        f = Path(run_dir) / name
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf8", errors="replace").splitlines():
            if name == "events.jsonl":
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("type") not in ("error", "turn.failed"):
                    continue
                line = json.dumps(e)
            if RATE_LIMIT_TEXT.search(line):
                hits.append(line[:400])
    return hits


class CodexBuilderRunner(NativeCodexRunner):
    """``NativeCodexRunner`` with a fresh CODEX_HOME, API-key authentication, apply_patch off, a run-time skill
    denylist and post-run rollout checks; ``run`` returns the same record as ``NativeCodexRunner.run``."""

    KEY_LABEL = "OPENAI-KEY"

    def __init__(self, *, binary, model, reasoning_effort, ledger, audit_root, permission_profile=":read-only",
                 timeout_seconds=900, tool_profile="bounded_mcp", mcp_servers=None,
                 config=None, environ=None):
        if config is None:
            raise ProtocolError("Codex builder needs its agent config")
        if model != config["model"] or reasoning_effort != config["effort"]:
            raise ProtocolError("Codex runner model/effort must match the agent config")
        if tool_profile != "bounded_mcp" or not mcp_servers:
            raise ProtocolError("Codex builder supports only the bounded MCP profile")
        super().__init__(binary=Path(binary), model=model, reasoning_effort=reasoning_effort, ledger=ledger,
                         audit_root=Path(audit_root), permission_profile=permission_profile,
                         timeout_seconds=timeout_seconds, tool_profile=tool_profile, mcp_servers=mcp_servers,
)
        self.cfg, self.environ = config, environ
        self.key_env = config["api_key_env"]
        self.child_key_env = config.get("child_key_env", "CODEX_API_KEY")
        self.codex_home = None
        self.disabled_skills = []

    def skill_roots(self):
        environ = os.environ if self.environ is None else self.environ
        home = Path(environ.get("USERPROFILE") or environ.get("HOME") or Path.home())
        roots = [home / ".agents" / "skills", home / ".codex" / "skills"]
        if self.codex_home is not None:
            roots.append(Path(self.codex_home) / "skills")
        return roots

    def command(self, workspace, output, schema=None, images=None):
        args = super().command(workspace, output, schema, images)
        args = launcher(self.binary, self.environ) + args[1:]
        self.disabled_skills = skill_denylist(self.skill_roots())
        i = args.index("--")
        extra = ["-c", "include_apply_patch_tool=false"]
        if self.disabled_skills:
            extra += ["-c", skills_setting(self.disabled_skills)]
        return args[:i] + extra + args[i:]

    def cli_environment(self, key):
        env = base_environment(self.environ)
        for k in ("TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
                  "XDG_RUNTIME_DIR"):
            value = (os.environ if self.environ is None else self.environ).get(k)
            if value:
                env[k] = value
        env.update(CODEX_HOME=str(self.codex_home), NO_COLOR="1")
        env[self.child_key_env] = key
        return env

    def run(self, *, workspace, prompt, output_schema=None, role="builder", images=None, timeout_seconds=None):
        if role not in ROLES:
            raise ProtocolError("Codex runner is a builder agent only")
        if images:
            raise ProtocolError("Image input is not released to the Codex builder")
        workspace = Path(workspace).resolve(strict=True)
        if not workspace.is_dir() or not isinstance(prompt, str) or not prompt.strip():
            raise ProtocolError("Native run needs fresh released workspace and prompt")
        timeout = check_timeout(self.timeout if timeout_seconds is None else min(self.timeout, timeout_seconds))
        run_dir = self.audit_root / ("native-" + uuid.uuid4().hex)
        run_dir.mkdir(parents=True)
        self.codex_home = run_dir / "codex_home"
        self.codex_home.mkdir()
        schema_path = run_dir / "schema.json" if output_schema is not None else None
        if schema_path:
            write_json(schema_path, output_schema)
        output = run_dir / "response.txt"
        command = self.command(workspace, output, schema_path, [])
        request = {"prompt": prompt, "workspace": str(workspace), "output_schema": output_schema, "images": []}
        write_json(run_dir / "request.json", request)
        invocation = {"args": command, "binary_sha256": file_hash(self.binary), "config_hash": digest(command),
                      "cli_package": self.cfg["cli"]["package"], "cli_version_documented": self.cfg["cli"]["version"],
                      "permission_profile_configured": self.permission_profile, "native_tools": ["code_mode_host"],
                      "bare_model_equivalence": False, "tool_profile": self.tool_profile,
                      "mcp_servers_configured": list(self.mcp_servers), "disabled_skills": self.disabled_skills,
                      "system_prompt_mode": "codex_default_base_instructions",
                      "credential_channel": "env %s in the CLI child only (value of %s)" % (self.child_key_env, self.key_env),
                      "session_policy": "fresh CODEX_HOME per call; exact rollout copied redacted",
                      "formal_isolation_verified": False, "workspace_is_security_boundary": False,
                      "caveat": "Explicit host read-only profile is not proven read isolation."}
        write_json(run_dir / "invocation.json", invocation)
        call_id = self.ledger.reserve(role=role, model=self.model, effort=self.effort,
                                      request_hash=digest(request), artifact_directory=str(run_dir))
        start, status, usage, key = time.monotonic(), "failed", None, None
        metadata = dict(invocation, transport="codex_native_agent", automatic_outer_retry=False)
        events = []
        capture = {"status": "pending", "complete_trajectory_verified": False}
        try:
            key = api_key(self.key_env, self.environ)
            env = self.cli_environment(key)
            metadata["environment_keys"] = sorted(env)
            metadata["credential_variables"] = keys_in_environment(env)
            try:
                with (run_dir / "events.jsonl").open("wb") as out, (run_dir / "stderr.txt").open("wb") as err:
                    proc = run_process_tree(command, input=prompt.encode("utf8"), cwd=workspace, env=env,
                                            stdout=out, stderr=err, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                status = "timeout"
                raise ProtocolError("Codex timed out; process tree terminated, no automatic retry") from exc
            finally:
                env = None
            events = [parse_json(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]
            completed = [e for e in events if e.get("type") == "turn.completed"]
            usage = completed[-1].get("usage") if completed else None
            metadata.update(exit_code=proc.returncode, completed_turns=len(completed))
            if proc.returncode or len(completed) != 1 or any(e.get("type") in {"turn.failed", "error"} for e in events) or not output.is_file():
                raise ProtocolError("Codex did not finish an auditable turn")
            response = read_json(output) if output_schema is not None else output.read_text(encoding="utf8")
            if output_schema is not None:
                write_json(run_dir / "response.json", response)
            status = "completed"
        except Exception as exc:
            metadata["error_type"] = type(exc).__name__
            metadata["error"] = str(exc)[:500]
            if status != "completed":
                hits = rate_limit_evidence(run_dir)
                if hits:
                    metadata.update(error_category="provider_rate_limit", failure_class="provider_rate_limit",
                                    provider_rate_limit_evidence=hits[:3])
            self._finish(run_dir, call_id, start, status, usage, metadata, events, capture, key)
            raise
        self._finish(run_dir, call_id, start, status, usage, metadata, events, capture, key)
        findings = rollout_context_findings(run_dir)
        write_json(run_dir / "context_check.json", {"disabled_skills": self.disabled_skills, "findings": findings})
        if findings:
            raise ProtocolError("Codex context check failed (call spent, result not accepted): " + ", ".join(findings))
        return {"response": response, "call_id": call_id, "usage": usage, "status": status,
                "audit_directory": str(run_dir), "formal_isolation_verified": False, "rollout_capture": capture}

    def _finish(self, run_dir, call_id, start, status, usage, metadata, events, capture, key):
        try:
            if not events and (run_dir / "events.jsonl").is_file():
                for line in (run_dir / "events.jsonl").read_text(encoding="utf8").splitlines():
                    try:
                        events.append(parse_json(line))
                    except ValueError:
                        pass
            capture.update(capture_session_rollout(events, audit_directory=run_dir, codex_home=self.codex_home,
                                                   secret_values=[key] if key else []))
        except Exception as exc:  # noqa: BLE001
            capture.update(status="unavailable", reason="rollout_capture_failed", error_type=type(exc).__name__)
        metadata["rollout_capture"] = capture
        leaked = scan_for_secret(run_dir, key, self.KEY_LABEL) if key else []
        if leaked:
            metadata["secret_found_and_scrubbed_in"] = leaked
            status = "failed" if status == "completed" else status
        write_json(run_dir / "key_scan.json", {"scanned": True, "files_with_key": leaked})
        elapsed = time.monotonic() - start
        write_json(run_dir / "result.json", {"call_id": call_id, "status": status, "usage": usage, "wall_seconds": elapsed, **metadata})
        self.ledger.finish(call_id, status=status, wall_seconds=elapsed, usage=usage, metadata=metadata)
        if leaked:
            raise ProtocolError("API key found in a written file (scrubbed); result not accepted")

