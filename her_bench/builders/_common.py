"""Shared helpers for the builder adapters: configuration, CLI resolution, environments and secret handling.

API keys are read only from the parent process environment, handed only to the child process environment that needs
them, and never written to disk. Every adapter scans its run directory after the run; a key found in any file is
scrubbed and the call is not accepted.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import shutil
from pathlib import Path

from ..io import ProtocolError, read_json

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
SCRIPT_SUFFIXES = (".js", ".mjs", ".cjs")
NODE_ENV = "HERBENCH_NODE"

# Non-secret variables a CLI child may inherit (Windows and POSIX). Everything else is dropped.
PASS_ENV = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "PATH", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
            "OS", "SYSTEMDRIVE", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES",
            "PROGRAMDATA", "USERNAME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "SSL_CERT_FILE",
            "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS", "REQUESTS_CA_BUNDLE")
PROXY_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy", "all_proxy")
# The controller MCP server (bounded_mcp.py -> docker) keeps the real user profile so the docker CLI finds its context.
MCP_PASS_ENV = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "PATH", "TEMP", "TMP", "TMPDIR", "USERPROFILE", "HOME",
                "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
                "PROGRAMW6432", "SYSTEMDRIVE", "USERNAME", "USER", "LANG", "LC_ALL", "XDG_RUNTIME_DIR", "PYTHONPATH",
                "PYTHONIOENCODING", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_CERT_PATH",
                "DOCKER_TLS_VERIFY")
# Every provider key variable known to the adapters; the controller MCP child always gets all of them blanked.
KEY_VARIABLES = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY", "MOONSHOT_API_KEY",
                 "DEEPSEEK_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "LITELLM_MASTER_KEY")
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def load_agent_config(agent):
    path = CONFIG_DIR / (agent + ".json")
    if not path.is_file():
        raise ProtocolError("Unknown builder agent: %r" % agent)
    cfg = read_json(path)
    validate_config(cfg)
    if cfg["agent_id"] != agent:
        raise ProtocolError("Config agent_id %r does not match file %s" % (cfg["agent_id"], path.name))
    return cfg


def validate_config(cfg):
    required = ("agent_id", "kind", "label", "cli", "model", "effort", "api_key_env", "system_prompt")
    for key in required:
        if not cfg.get(key):
            raise ProtocolError("Builder config missing " + key)
    cli = cfg["cli"]
    for key in ("package", "version", "command", "binary_env"):
        if not cli.get(key):
            raise ProtocolError("Builder config cli missing " + key)
    if cfg["effort"] not in EFFORTS or cfg["effort"] not in cfg.get("effort_values", EFFORTS):
        raise ProtocolError("Builder effort %r not allowed" % cfg["effort"])
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", cfg["api_key_env"]):
        raise ProtocolError("api_key_env must be an environment variable name")
    text = json.dumps(cfg)
    if re.search(r"(?i)(?<![a-z])[a-z]:[/\\]|/home/|/Users/|sha256", text):
        raise ProtocolError("Builder config must not hold machine paths or binary pins")
    return cfg


def resolve_cli(cli, environ=None):
    """The CLI entry: the file named by the config's binary env variable, else the command found on PATH."""
    environ = os.environ if environ is None else environ
    override = environ.get(cli["binary_env"])
    path = Path(override) if override else None
    if path is None:
        found = shutil.which(cli["command"], path=environ.get("PATH"))
        if not found:
            raise ProtocolError("%s not found: install %s@%s (npm i -g %s@%s) or set %s"
                                % (cli["command"], cli["package"], cli["version"], cli["package"], cli["version"],
                                   cli["binary_env"]))
        path = Path(found)
    if not path.is_file():
        raise ProtocolError("CLI entry is not a file: %s" % path)
    return path.resolve()


def launcher(binary, environ=None):
    """argv prefix that runs the CLI entry (node for a JavaScript entry script)."""
    binary = Path(binary)
    if binary.suffix.lower() in SCRIPT_SUFFIXES:
        environ = os.environ if environ is None else environ
        node = environ.get(NODE_ENV) or shutil.which("node", path=environ.get("PATH"))
        if not node:
            raise ProtocolError("node is required to run %s (set %s)" % (binary.name, NODE_ENV))
        return [str(Path(node).resolve()), str(binary)]
    return [str(binary)]


def api_key(name, environ=None):
    """The key value from the parent environment; never printed, logged, written or put in a prompt."""
    environ = os.environ if environ is None else environ
    value = (environ.get(name) or "").strip()
    if len(value) < 8 or any(c.isspace() for c in value):
        raise ProtocolError("%s is not set" % name)
    return value


def base_environment(environ=None, *, proxies=True):
    environ = os.environ if environ is None else environ
    names = PASS_ENV + (PROXY_ENV if proxies else ())
    return {k: environ[k] for k in names if environ.get(k)}


def fresh_home(env, home, tmp):
    """Point every home/profile/temp variable of a child environment at fresh per-run directories."""
    home, tmp = Path(home), Path(tmp)
    dirs = [home, tmp, home / "AppData" / "Roaming", home / "AppData" / "Local", home / ".config", home / ".local" / "share",
            home / ".cache", home / ".local" / "state"]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    h = str(home)
    env.update(HOME=h, USERPROFILE=h, TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp),
               APPDATA=str(home / "AppData" / "Roaming"), LOCALAPPDATA=str(home / "AppData" / "Local"),
               XDG_CONFIG_HOME=str(home / ".config"), XDG_DATA_HOME=str(home / ".local" / "share"),
               XDG_CACHE_HOME=str(home / ".cache"), XDG_STATE_HOME=str(home / ".local" / "state"))
    if os.name == "nt" and len(h) > 2 and h[1] == ":":
        env.update(HOMEDRIVE=h[:2], HOMEPATH=h[2:])
    return env


def mcp_environment(spec, environ=None, *, keep_proxies=True):
    """Environment for the controller MCP child: real profile for docker, every provider key blanked."""
    environ = os.environ if environ is None else environ
    env = {k: environ[k] for k in MCP_PASS_ENV if environ.get(k)}
    if keep_proxies:
        env.update({k: environ.get(k, "") for k in PROXY_ENV})
    env.update(spec.get("env") or {})
    for k in KEY_VARIABLES + ("ANTHROPIC_BASE_URL", "CLAUDE_CONFIG_DIR"):
        env[k] = ""
    return env


def keys_in_environment(env):
    """Names of variables that hold a non-empty value and look like credentials."""
    return sorted(k for k, v in env.items() if v and re.search(r"(?i)(?:API_KEY|AUTH_TOKEN|SECRET|PASSWORD|MASTER_KEY)", k))


def check_timeout(timeout):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ProtocolError("Native call deadline exhausted")
    return timeout


def ancestor_context(workspace, files, cwd_dirs=()):
    """First project context file found in the workspace or any ancestor (cwd-only names checked in the workspace)."""
    workspace = Path(workspace)
    for folder in (workspace, *workspace.parents):
        for name in files:
            if (folder / name).exists():
                return str(folder / name)
    for name in cwd_dirs:
        if (workspace / name).exists():
            return str(workspace / name)
    return None


def scan_for_secret(root, secret, label="KEY"):
    """Every file under root holding the secret bytes is scrubbed in place (gzip files are checked decompressed).
    Returns the relative paths that held it."""
    if not secret:
        return []
    needle, found, mark = secret.encode("utf8"), [], ("[REDACTED-%s]" % label).encode()
    for f in Path(root).rglob("*"):
        if not f.is_file():
            continue
        try:
            data = f.read_bytes()
        except OSError:
            continue
        if f.suffix == ".gz":
            try:
                plain = gzip.decompress(data)
            except (OSError, EOFError):
                plain = b""
            if needle in plain:
                f.write_bytes(gzip.compress(plain.replace(needle, mark)))
                found.append(f.relative_to(root).as_posix())
                continue
        if needle in data:
            f.write_bytes(data.replace(needle, mark))
            found.append(f.relative_to(root).as_posix())
    return found


def decode_final_json(text, label="Builder"):
    t = (text or "").strip()
    m = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", t, flags=re.S)
    try:
        value = json.loads(m.group(1) if m else t)
    except ValueError as exc:
        raise ProtocolError("%s final message is not a JSON object" % label) from exc
    if not isinstance(value, dict):
        raise ProtocolError("%s final message is not a JSON object" % label)
    return value


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def schema_instruction(output_schema):
    return ("\n\nYour final message must be exactly one JSON object (no markdown fences, no other text) "
            "that validates against this JSON schema: " + json.dumps(output_schema, sort_keys=True))


def stop_process_tree(proc, timeout=30):
    """Terminate a long-lived helper process and its children."""
    import subprocess
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        import signal
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
