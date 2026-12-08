"""Builder agents: a model inside its own agent CLI, editing a research harness in a Docker container through the
controller MCP server (container_list/read/write/exec only; no host tools).

Registry
--------
``AGENTS`` maps every released builder id to its runner class; the model, effort, CLI package/version and API-key
variable come from ``builders/configs/<agent>.json``. Each builder needs its CLI installed
(``npm i -g <package>@<version>``; the entry is found on PATH or through the config's ``cli.binary_env`` variable) and
one API key in the environment:

==================  ===============================  ==================
agent id            CLI                              key variable
==================  ===============================  ==================
claude-code         Claude Code                      ANTHROPIC_API_KEY
claude-code-haiku55 Claude Code                      ANTHROPIC_API_KEY
codex               Codex CLI                        OPENAI_API_KEY
codex-luna          Codex CLI                        OPENAI_API_KEY
kimi                Kimi Code CLI                    MOONSHOT_API_KEY
deepseek            DeepSeek Harness (dsh)           DEEPSEEK_API_KEY
gemini              Gemini CLI                       GEMINI_API_KEY
cc-deepseek         Claude Code -> DeepSeek          DEEPSEEK_API_KEY
cc-kimi             Claude Code -> Moonshot          MOONSHOT_API_KEY
cc-gemini           Claude Code -> LiteLLM -> Gemini GEMINI_API_KEY
cc-gpt61sol         Claude Code -> LiteLLM -> OpenAI OPENAI_API_KEY
cc-luna             Claude Code -> LiteLLM -> OpenAI OPENAI_API_KEY
==================  ===============================  ==================

``cc-gemini``/``cc-gpt61sol``/``cc-luna`` also need ``litellm[proxy]`` at the pinned version (``litellm`` on PATH);
``deepseek`` needs the ``zstandard`` Python package to read its session log. The ``cc-gpt61sol``/``cc-luna`` path
(LiteLLM to the OpenAI API) differs from the endpoint of the corresponding paper runs.

Contract
--------
``make_builder(agent_id, *, ledger, audit_root, profile)`` returns an
``evolution_native.NativeBuilder`` with the agent's runner, model and effort and ``interface.json``.
``profile`` = ``{"image_id", "resources", "native_timeout_seconds", "max_tool_calls", "max_artifact_bytes",
"max_artifact_entries", "max_input_bytes"}`` (``max_input_bytes`` is optional). Its methods:

* ``builder.evolve(request=..., inputs=...)`` -> ``{"candidate_relative_path": str, "files": [tree rows]}``;
* ``builder.select(request=..., inputs=...)`` -> ``{"version_id": str, "reason": str}``.

Each operation makes exactly one native invocation (never retried) and appends ``EXTRA_PROMPT`` (+ the apply_patch
note for Codex builders) to the operation prompt. The caller stages ``/inputs`` (including
``EVOLVER_V2_NOTES.txt``, ``change_manifest.schema.json`` and ``PLATFORM_FACTS.txt`` = ``PLATFORM_FACTS``).

``run_builder(agent_id, *, request, inputs, ledger, audit_root, profile, selection=False)`` = ``make_builder(...)`` followed by
``evolve``/``select``; same return values.

``make_runner(agent_id, *, ledger, audit_root, mcp_servers, timeout_seconds)`` returns the bare runner;
``runner.run(workspace=<fresh empty dir>, prompt=str, output_schema=None|schema, role="builder",
timeout_seconds=None)`` -> ``{"response", "call_id", "usage", "status", "audit_directory",
"formal_isolation_verified": False, "rollout_capture", ...}``. Every runner records one ledger call, keeps the exact
trajectory under ``audit_directory`` and raises ``ProtocolError``/``ProviderRateLimit`` when the run is not
accepted.

``build_h0(agent_id, output, *, image_id=None)`` -> ``(result, error)``: the agent builds its initial harness from
scratch (no scientific tasks) in a fresh builder container, from ``prompts/builder_h0.txt`` and
``runtime/interface.json``; the artifacts are frozen as delivered under ``output/artifacts``.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

from ..io import ProtocolError, file_hash, write_json
from ._common import load_agent_config, resolve_cli
from .claude_code import ClaudeCodeBuilderRunner
from .claude_code_thirdparty import ThirdPartyClaudeCodeRunner
from .codex import APPLY_PATCH_NOTE, CodexBuilderRunner
from .deepseek import DeepseekBuilderRunner
from .gemini import GeminiBuilderRunner
from .kimi import KimiBuilderRunner

PACKAGE = Path(__file__).resolve().parents[1]
INTERFACE = "interface.json"
INTERFACE_PATH = PACKAGE / "runtime" / INTERFACE
BUILDER_PROMPT = PACKAGE / "prompts" / "builder_h0.txt"
H0_REQUEST = PACKAGE / "prompts" / "h0_build_request.txt"
PLATFORM_FACTS = PACKAGE / "prompts" / "platform_facts.txt"
BUILDER_IMAGE_TAG = "her-bench/builder:latest"
# Model-facing name: builders and the judge see their tools as mcp__mrhbench__*.
MCP_SERVER = "mrhbench"

RUNNERS = {
    "claude_code": ClaudeCodeBuilderRunner,
    "claude_code_thirdparty": ThirdPartyClaudeCodeRunner,
    "codex": CodexBuilderRunner,
    "kimi": KimiBuilderRunner,
    "deepseek": DeepseekBuilderRunner,
    "gemini": GeminiBuilderRunner,
}
AGENTS = {
    "claude-code": "claude_code",
    "claude-code-haiku55": "claude_code",
    "codex": "codex",
    "codex-luna": "codex",
    "kimi": "kimi",
    "deepseek": "deepseek",
    "gemini": "gemini",
    "cc-deepseek": "claude_code_thirdparty",
    "cc-kimi": "claude_code_thirdparty",
    "cc-gemini": "claude_code_thirdparty",
    "cc-gpt61sol": "claude_code_thirdparty",
    "cc-luna": "claude_code_thirdparty",
}

EXTRA_PROMPT = (" IMPORTANT platform limit: a single container command whose output exceeds 1 MiB (1048576 bytes) ends "
                "the container session for the rest of this round (no later tool call succeeds and nothing can be delivered). "
                "Never print several input files at once; /inputs/builder_view.json alone is larger than 1 MiB. Check sizes "
                "first (ls -l, wc -c), read large files in pieces (head -c / tail -c / Python slicing) or redirect output to a "
                "file under /work and read it in parts."
                " Also read /inputs/EVOLVER_V2_NOTES.txt. change_manifest.json must validate against "
                "/inputs/change_manifest.schema.json. Previous versions are under /inputs/history (read-only). "
                "Start from /inputs/version_summary.json (per-version aggregate scores, small) and /inputs/scores/<version>.json "
                "(per-task scores); read per-task records with public feedback from /inputs/records/<version>/<task key>.json. "
                "Raw public evidence (traces) of every evaluated version is under /inputs/search_evidence/<version>/<task key>/; "
                "read it on demand. You may base the next version on any earlier version (no parent-selection rule).")
FACTS_NOTE = (" Also read /inputs/PLATFORM_FACTS.txt: verified facts about the running platform (return types, error"
              " categories, reserved paths under /work, submission and collection rules) that the interface leaves implicit.")

H0_RESOURCES = {"cpus": 1, "memory_mb": 512, "disk_mb": 128, "pids_limit": 64, "wall_seconds": 1500}
H0_TOOL_CALLS = 200
CONTAINER_TOOLS = ["container_read", "container_write", "container_list", "container_exec"]


def agent_config(agent_id):
    """The agent's config dict plus ``runner`` (class) and ``kind``."""
    if agent_id not in AGENTS:
        raise ProtocolError("Unknown builder agent: %r" % agent_id)
    cfg = load_agent_config(agent_id)
    if cfg["kind"] != AGENTS[agent_id]:
        raise ProtocolError("Config kind %r does not match the registry" % cfg["kind"])
    if cfg["kind"] == "claude_code_thirdparty":
        from .claude_code_thirdparty import validate_thirdparty_config
        validate_thirdparty_config(cfg)
    return dict(cfg, runner=RUNNERS[cfg["kind"]])


def cli_model(cfg):
    """The model id handed to the CLI (``cli_model`` for Claude Code on a third-party model)."""
    return cfg.get("cli_model") or cfg["model"]


def resolve_binary(agent_id, environ=None):
    return resolve_cli(agent_config(agent_id)["cli"], environ)


class _PromptAppend:
    """Runner adapter appending fixed operation notes to every prompt."""

    def __init__(self, inner, extra):
        self.inner, self.extra = inner, extra

    def run(self, *, prompt, **kw):
        return self.inner.run(prompt=prompt + self.extra, **kw)


def prompt_suffix(agent_id):
    cfg = agent_config(agent_id)
    return EXTRA_PROMPT + FACTS_NOTE + (APPLY_PATCH_NOTE if cfg["kind"] == "codex" else "")


def runner_factory(agent_id, *, environ=None, **runner_kw):
    """``factory(**NativeBuilder kwargs) -> runner`` bound to the agent config."""
    cfg = agent_config(agent_id)
    cls = cfg["runner"]
    clean = {k: v for k, v in cfg.items() if k != "runner"}

    def make(**kw):
        return cls(config=clean, environ=environ, **runner_kw, **kw)
    return make


def apply_time_overrides(agent_id, profile):
    """Per-agent edit time overrides (slow provider decoding); tool-call budgets unchanged."""
    cfg = agent_config(agent_id)
    prof = copy.deepcopy(profile)
    if cfg.get("edit_wall_seconds"):
        prof["resources"] = dict(prof["resources"], wall_seconds=cfg["edit_wall_seconds"])
        prof["native_timeout_seconds"] = cfg["edit_native_timeout_seconds"]
    return prof


def make_builder(agent_id, *, ledger, audit_root, profile, session_factory=None, environ=None, binary=None,
                 time_overrides=True):
    """``NativeBuilder`` for this agent (see the module docstring for the contract)."""
    from ..container_runtime import ContainerSession
    from ..evolution_native import NativeBuilder
    cfg = agent_config(agent_id)
    prof = apply_time_overrides(agent_id, profile) if time_overrides else copy.deepcopy(profile)
    cap = prof.pop("max_input_bytes", None)
    if session_factory is None:
        session_factory = functools.partial(ContainerSession, max_input_bytes=cap) if cap else ContainerSession
    binary = Path(binary) if binary else resolve_cli(cfg["cli"], environ)
    inner = runner_factory(agent_id, environ=environ)
    suffix = prompt_suffix(agent_id)
    return NativeBuilder(binary=binary, ledger=ledger, audit_root=audit_root,
                                    runner_factory=lambda **kw: _PromptAppend(inner(**kw), suffix),
                                    session_factory=session_factory, model=cli_model(cfg), reasoning_effort=cfg["effort"],
                                    interface=INTERFACE, **prof)


def run_builder(agent_id, *, request, inputs, ledger, audit_root, profile, selection=False, **kw):
    """One builder operation: ``select`` if ``selection`` else ``evolve`` (see the module docstring)."""
    builder = make_builder(agent_id, ledger=ledger, audit_root=audit_root, profile=profile, **kw)
    return builder.select(request=request, inputs=inputs) if selection else builder.evolve(request=request, inputs=inputs)


def make_runner(agent_id, *, ledger, audit_root, mcp_servers, timeout_seconds, environ=None, binary=None):
    """The bare runner of this agent with the bounded MCP profile."""
    cfg = agent_config(agent_id)
    binary = Path(binary) if binary else resolve_cli(cfg["cli"], environ)
    kw = dict(binary=binary, model=cli_model(cfg), reasoning_effort=cfg["effort"], ledger=ledger,
              audit_root=Path(audit_root), timeout_seconds=timeout_seconds, tool_profile="bounded_mcp",
              mcp_servers=mcp_servers)
    if cfg["kind"] == "codex":
        kw["permission_profile"] = ":read-only"
    return runner_factory(agent_id, environ=environ)(**kw)


def builder_image_id(tag=BUILDER_IMAGE_TAG):
    """Immutable image id of the local builder image (built from docker/builder/Dockerfile)."""
    proc = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", tag], capture_output=True, text=True)
    image = proc.stdout.strip()
    if proc.returncode or not image.startswith("sha256:"):
        raise ProtocolError("Builder image %s not found; build it from docker/builder/Dockerfile" % tag)
    return image


def h0_server_spec(manifest_path, kind):
    server = {"command": sys.executable, "args": [str(PACKAGE / "bounded_mcp.py"), "--manifest", str(manifest_path)],
              "enabled_tools": list(CONTAINER_TOOLS)}
    if kind == "codex":
        server.update(required=True, tool_timeout_sec=120, default_tools_approval_mode="approve")
    return server


def build_h0(agent_id, output, *, image_id=None, environ=None, binary=None, ledger=None):
    """The agent builds its initial harness from scratch; returns ``(result, error)``.

    Release: ``BUILDER_PROMPT.txt`` and ``interface.json`` under ``/inputs``, the H0 request text as prompt, a fresh
    builder container (1 CPU / 512 MB / 128 MB disk / 64 PIDs / 1500 s unless the agent config sets
    ``h0_wall_seconds``) and 200 MCP container tool calls. The artifacts are collected as delivered."""
    from ..container_runtime import ContainerSession
    from ..costs import CallLedger
    output = Path(output).resolve()
    if output.exists():
        raise ProtocolError("Fresh output required")
    cfg = agent_config(agent_id)
    resources = dict(H0_RESOURCES, wall_seconds=cfg.get("h0_wall_seconds", H0_RESOURCES["wall_seconds"]))
    image_id = image_id or builder_image_id()
    inputs = {"BUILDER_PROMPT.txt": BUILDER_PROMPT, "interface.json": INTERFACE_PATH}
    hashes = {k: file_hash(v) for k, v in inputs.items()}
    prompt = H0_REQUEST.read_text(encoding="utf8")
    binary = Path(binary) if binary else resolve_cli(cfg["cli"], environ)
    output.mkdir(parents=True)
    ledger = ledger or CallLedger(output / "calls")
    clean = Path(tempfile.mkdtemp(prefix="her-bench-h0-builder-"))
    session = ContainerSession(image_id=image_id, resources=dict(resources), input_files=dict(inputs),
                               input_hashes=hashes, audit_dir=output / "controller_container").start()
    manifest = {"records": [], "max_tool_calls": H0_TOOL_CALLS, "state_path": str(output / "tool_state.json"),
                "allowed_tools": list(CONTAINER_TOOLS),
                "container": {"image_id": image_id, "resources": resources, "input_files": {},
                              "audit_dir": str(output / "server_container"),
                              "attached_session": {"cid": session.cid, "owner": session.owner,
                                                   "deadline_monotonic": session.deadline}}}
    write_json(output / "server_manifest.json", manifest)
    runner = None
    result, error = None, None
    try:
        runner = make_runner(agent_id, ledger=ledger, audit_root=output / "runs",
                             mcp_servers={MCP_SERVER: h0_server_spec(output / "server_manifest.json", cfg["kind"])},
                             timeout_seconds=resources["wall_seconds"] - 20, environ=environ, binary=binary)
        write_json(output / "release.json", {"scientific_tasks_released": 0, "files": hashes, "resources": resources,
                                             "agent": agent_id, "model": cfg["model"], "effort": cfg["effort"],
                                             "cli_package": cfg["cli"]["package"], "cli_version": cfg["cli"]["version"],
                                             "binary_sha256": file_hash(binary), "image_id": image_id,
                                             "prompt_sha256": hashlib.sha256(prompt.encode("utf8")).hexdigest(),
                                             "system_prompt": cfg["system_prompt"], "formal_isolation_verified": False})
        (output / "prompt.txt").write_text(prompt, encoding="utf8")
        result = runner.run(workspace=clean, prompt=prompt, role="builder",
                            timeout_seconds=min(resources["wall_seconds"] - 20, session.remaining_seconds - 5))
    except Exception as exc:  # noqa: BLE001  reported, never retried
        error = "%s: %s" % (type(exc).__name__, exc)
    finally:
        try:
            inventory = session.artifacts(output / "artifacts", max_bytes=8 * 1024 * 1024, max_files=500)
            write_json(output / "artifact_inventory.json", inventory)
        finally:
            session.close()
    write_json(output / "result.json", {"call": result, "error": error,
                                        "harness_present": (output / "artifacts" / "harness.py").is_file(),
                                        "frozen_as_is": True, "human_repair": False})
    return result, error


__all__ = ["AGENTS", "RUNNERS", "EXTRA_PROMPT", "FACTS_NOTE", "PLATFORM_FACTS", "BUILDER_PROMPT", "agent_config",
           "make_builder", "run_builder", "make_runner", "build_h0", "builder_image_id", "prompt_suffix"]
