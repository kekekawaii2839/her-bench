"""Offline tests of the builder adapters: configs, command lines, child environments, key handling, isolation
settings and post-run audits. No CLI, model, network or Docker call is made."""
import gzip
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from her_bench import builders as B  # noqa: E402
from her_bench.builders import _common as C  # noqa: E402
from her_bench.builders import admissibility, claude_code_thirdparty as cct, codex as cx  # noqa: E402
from her_bench.builders import deepseek as ds, dsh_mcp_shim, gemini as gm, gemini_mcp, kimi as km  # noqa: E402
from her_bench.io import ProtocolError  # noqa: E402

KEY = "sk-test-0123456789abcdef"
KEY_VARS = set(C.KEY_VARIABLES)
SERVER = "mrhbench"
TOOLS = ["container_read", "container_list", "container_write", "container_exec"]
RESOURCES = {"cpus": 1, "memory_mb": 1024, "disk_mb": 512, "pids_limit": 64, "wall_seconds": 3600}
PROFILE = {"image_id": "sha256:" + "0" * 64, "resources": RESOURCES, "native_timeout_seconds": 3300,
           "max_tool_calls": 300, "max_artifact_bytes": 64 * 1024 * 1024, "max_artifact_entries": 2000,
           "max_input_bytes": 768 * 1024 * 1024}


class FakeLedger:
    def __init__(self):
        self.rows = {}

    def reserve(self, **kw):
        cid = len(self.rows) + 1
        self.rows[cid] = dict(kw, status="reserved")
        return cid

    def finish(self, cid, *, status, wall_seconds, usage, metadata):
        self.rows[cid].update(status=status, usage=usage, metadata=metadata)


def parent_env(**extra):
    env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
           "HOME": "/real/home", "USERPROFILE": "/real/home", "ANTHROPIC_API_KEY": KEY, "OPENAI_API_KEY": KEY,
           "MOONSHOT_API_KEY": KEY, "DEEPSEEK_API_KEY": KEY, "GEMINI_API_KEY": KEY, "GOOGLE_API_KEY": "g-" + KEY,
           "CLAUDE_CODE_SOMETHING": "x", "ANTHROPIC_BASE_URL": "http://elsewhere", "CODEX_HOME": "/real/codex",
           "KIMI_CODE_HOME": "/real/kimi", "DSH_HOME": "/real/dsh", "GEMINI_CLI_HOME": "/real/gemini"}
    env.update(extra)
    return {k: v for k, v in env.items() if v is not None}


def mcp_servers():
    return {SERVER: {"command": sys.executable, "args": ["/pkg/her_bench/bounded_mcp.py", "--manifest", "m.json"],
                     "enabled_tools": list(TOOLS), "required": True, "tool_timeout_sec": 120,
                     "default_tools_approval_mode": "approve"}}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="builders-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.binary = self.tmp / "cli.exe"
        self.binary.write_bytes(b"fake")
        self.environ = parent_env()

    def runner(self, agent, **kw):
        cfg = {k: v for k, v in B.agent_config(agent).items() if k != "runner"}
        cls = B.RUNNERS[cfg["kind"]]
        args = dict(binary=self.binary, model=B.cli_model(cfg), reasoning_effort=cfg["effort"], ledger=FakeLedger(),
                    audit_root=self.tmp / "audit", timeout_seconds=100, tool_profile="bounded_mcp",
                    mcp_servers=mcp_servers(), config=cfg, environ=self.environ)
        if cfg["kind"] == "codex":
            args["permission_profile"] = ":read-only"
        args.update(kw)
        return cls(**args)

    def assert_only_key(self, env, name):
        held = {k for k in env if k in KEY_VARS and env[k]}
        self.assertEqual(held, {name} if name else set())
        self.assertEqual([k for k in C.keys_in_environment(env) if k != name], [])


class ConfigTests(Base):
    def test_registry_and_configs(self):
        self.assertEqual(set(B.AGENTS), {"claude-code", "claude-code-haiku55", "codex", "codex-luna", "kimi", "deepseek",
                                         "gemini", "cc-deepseek", "cc-kimi", "cc-gemini", "cc-gpt61sol", "cc-luna"})
        expected_keys = {"claude_code": "ANTHROPIC_API_KEY", "codex": "OPENAI_API_KEY", "kimi": "MOONSHOT_API_KEY",
                         "deepseek": "DEEPSEEK_API_KEY", "gemini": "GEMINI_API_KEY"}
        for agent in B.AGENTS:
            cfg = B.agent_config(agent)
            self.assertEqual(cfg["agent_id"], agent)
            self.assertIn(cfg["effort"], cfg.get("effort_values", C.EFFORTS))
            if cfg["kind"] in expected_keys:
                self.assertEqual(cfg["api_key_env"], expected_keys[cfg["kind"]])
            text = (C.CONFIG_DIR / (agent + ".json")).read_text(encoding="utf8")
            for bad in ("D:/", "C:/", "/home/", "sha256", "secrets", "key_file", "auth.json"):
                self.assertNotIn(bad, text)
        self.assertEqual(B.agent_config("cc-gemini")["gateway"]["provider_key_env"], "GEMINI_API_KEY")
        self.assertEqual(B.agent_config("cc-luna")["gateway"]["provider"], "openai")

    def test_config_rejects_paths_and_unknown(self):
        cfg = B.agent_config("kimi")
        bad = {k: v for k, v in cfg.items() if k != "runner"}
        bad["cli"] = dict(bad["cli"], command="D:/somewhere/kimi.exe")
        with self.assertRaises(ProtocolError):
            C.validate_config(bad)
        with self.assertRaises(ProtocolError):
            B.agent_config("not-a-builder")

    def test_resolve_cli(self):
        cli = B.agent_config("kimi")["cli"]
        self.assertEqual(C.resolve_cli(cli, {"HERBENCH_KIMI_BINARY": str(self.binary), "PATH": ""}), self.binary.resolve())
        with self.assertRaises(ProtocolError) as err:
            C.resolve_cli(cli, {"PATH": str(self.tmp / "empty")})
        self.assertIn("npm i -g @moonshot-ai/kimi-code@2.3.1", str(err.exception))
        script = self.tmp / "main.mjs"
        script.write_text("")
        node = self.tmp / "node.exe"
        node.write_bytes(b"")
        self.assertEqual(C.launcher(script, {C.NODE_ENV: str(node)}), [str(node.resolve()), str(script)])
        self.assertEqual(C.launcher(self.binary, {}), [str(self.binary)])

    def test_api_key_from_environment_only(self):
        self.assertEqual(C.api_key("OPENAI_API_KEY", self.environ), KEY)
        with self.assertRaises(ProtocolError):
            C.api_key("OPENAI_API_KEY", {})

    def test_scan_for_secret_scrubs_plain_and_gzip(self):
        (self.tmp / "a.txt").write_text("x " + KEY)
        (self.tmp / "b.jsonl.gz").write_bytes(gzip.compress(("y " + KEY).encode()))
        (self.tmp / "c.txt").write_text("clean")
        found = C.scan_for_secret(self.tmp, KEY, "T")
        self.assertEqual(sorted(found), ["a.txt", "b.jsonl.gz"])
        self.assertNotIn(KEY, (self.tmp / "a.txt").read_text())
        self.assertNotIn(KEY.encode(), gzip.decompress((self.tmp / "b.jsonl.gz").read_bytes()))

    def test_mcp_environment_blanks_keys(self):
        env = C.mcp_environment({"env": {}}, self.environ)
        self.assertTrue(all(env[k] == "" for k in KEY_VARS))
        self.assertEqual(env["HOME"], "/real/home")


class ClaudeCodeTests(Base):
    def test_command_isolation(self):
        r = self.runner("claude-code")
        args = r.command(self.tmp / "mcp.json", None)
        self.assertNotIn("--system-prompt", args)
        self.assertNotIn("--append-system-prompt", args)
        for flag in ("--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"):
            self.assertIn(flag, args)
        self.assertEqual(args[args.index("--tools") + 1], "")
        self.assertEqual(args[args.index("--setting-sources") + 1], "")
        self.assertEqual(args[args.index("--model") + 1], "claude-opus-5-5")
        self.assertEqual(args[args.index("--effort") + 1], "medium")
        allowed = args[args.index("--allowedTools") + 1].split(",")
        self.assertEqual(sorted(allowed), sorted("mcp__%s__%s" % (SERVER, t) for t in TOOLS))

    def test_rejects_system_prompt_and_wrong_model(self):
        with self.assertRaises(ProtocolError):
            self.runner("claude-code", system_prompt="x")
        with self.assertRaises(ProtocolError):
            self.runner("claude-code", model="claude-haiku-5-5")
        self.assertEqual(self.runner("claude-code-haiku55").model, "claude-haiku-5-5")

    def test_environment(self):
        r = self.runner("claude-code")
        run_dir = self.tmp / "run"
        env = r.cli_environment(run_dir, KEY)
        self.assert_only_key(env, "ANTHROPIC_API_KEY")
        self.assertTrue(Path(env["CLAUDE_CONFIG_DIR"]).is_relative_to(run_dir))
        self.assertTrue(Path(env["HOME"]).is_relative_to(run_dir))
        self.assertNotIn("ANTHROPIC_BASE_URL", env)
        self.assertFalse(any(k.startswith("CLAUDE_CODE_SOMETHING") for k in env))
        mcp = r.mcp_config()["mcpServers"][SERVER]["env"]
        self.assertEqual(mcp["ANTHROPIC_API_KEY"], "")
        self.assertFalse(any(KEY in json.dumps(v) for v in r.mcp_config().values()))

    def test_login_check(self):
        cfg_dir = self.tmp / "cfg"
        cfg_dir.mkdir()
        ok = B.claude_code.login_check({"init": {"apiKeySource": "ANTHROPIC_API_KEY"}}, cfg_dir)
        self.assertEqual(ok["errors"], [])
        bad = B.claude_code.login_check({"init": {"apiKeySource": "claude.ai"}}, cfg_dir)
        self.assertTrue(bad["errors"])
        (cfg_dir / ".credentials.json").write_text("{}")
        self.assertIn("credentials_file_in_fresh_config_dir",
                      B.claude_code.login_check({"init": {}}, cfg_dir)["errors"])

    def test_refused_unavailable_tool_rule(self):
        def parsed(result_text, is_error=True, declared=("mcp__x__container_read",)):
            return {"init": {"tools": list(declared), "mcp_servers": []}, "init_count": 1, "result_count": 1,
                    "unknown": [], "result": {}, "tool_uses": [{"id": "t1", "name": "Bash"}],
                    "tool_results": [{"tool_use_id": "t1"}],
                    "events": [{"type": "user", "message": {"content": [
                        {"type": "tool_result", "tool_use_id": "t1", "is_error": is_error, "content": result_text}]}}]}
        refused = admissibility.assess(parsed("<tool_use_error>Error: No such tool available: Bash"),
                                       allowed_tools=["mcp__x__container_read"])
        self.assertEqual(refused["status"], "admissible")
        self.assertIn("refused_unavailable_tool_calls:1", refused["warnings"])
        ran = admissibility.assess(parsed("ok", is_error=False), allowed_tools=["mcp__x__container_read"])
        self.assertEqual(ran["status"], "rejected_observed_activity")
        declared = admissibility.assess(parsed("<tool_use_error>Error: No such tool available", declared=("Bash",)),
                                        allowed_tools=["mcp__x__container_read"])
        self.assertNotEqual(declared["status"], "admissible")


class CodexTests(Base):
    def test_command(self):
        r = self.runner("codex")
        r.codex_home = self.tmp / "codex_home"
        args = r.command(self.tmp, self.tmp / "out.txt")
        self.assertEqual(args[1:3], ["--no-daemon", "exec"])
        self.assertIn("--ignore-user-config", args)
        self.assertIn("include_apply_patch_tool=false", args)
        self.assertIn('default_permissions=":read-only"', args)
        self.assertIn('model_reasoning_effort="medium"', args)
        self.assertEqual(args[args.index("-m") + 1], "gpt-6.1-sol")
        self.assertLess(args.index("include_apply_patch_tool=false"), args.index("--"))

    def test_skill_denylist(self):
        home = self.tmp / "home"
        skill = home / ".agents" / "skills" / "demo" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("x")
        self.environ = parent_env(HOME=str(home), USERPROFILE=str(home))
        r = self.runner("codex")
        r.codex_home = self.tmp / "codex_home"
        args = r.command(self.tmp, self.tmp / "out.txt")
        self.assertTrue(any(a.startswith("skills.config=") and "demo/SKILL.md" in a for a in args))

    def test_environment(self):
        r = self.runner("codex-luna")
        r.codex_home = self.tmp / "codex_home"
        env = r.cli_environment(KEY)
        self.assert_only_key(env, "CODEX_API_KEY")
        self.assertEqual(env["CODEX_HOME"], str(self.tmp / "codex_home"))
        self.assertEqual(r.model, "gpt-6-luna")

    def test_rollout_checks(self):
        run = self.tmp / "run"
        run.mkdir()
        self.assertEqual(cx.rollout_context_findings(run), ["rollout_missing"])
        rows = [{"type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec",
                                                      "input": "tools.apply_patch({})"}},
                {"type": "response_item", "payload": {"type": "message", "role": "developer",
                                                      "content": "<skills_instructions>"}}]
        (run / "session_rollout.redacted.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        self.assertEqual(sorted(cx.rollout_context_findings(run)), ["apply_patch_call", "skills_catalogue_in_context"])


class KimiTests(Base):
    def test_config_and_environment(self):
        r = self.runner("kimi")
        run = self.tmp / "run"
        run.mkdir()
        kimi_home, os_home, tmp, skills = r.prepare_home(run)
        toml = (kimi_home / "config.toml").read_text()
        self.assertIn('api_key_env = "MOONSHOT_API_KEY"', toml)
        self.assertIn('enabled = ["mcp__mrhbench__container_read"', toml)
        self.assertNotIn(KEY, toml)
        mcp = json.loads((kimi_home / "mcp.json").read_text())
        self.assertNotIn(KEY, json.dumps(mcp))
        self.assertEqual(mcp["mcpServers"][SERVER]["env"]["MOONSHOT_API_KEY"], "")
        env = km.child_environment(os_home=os_home, kimi_home=kimi_home, tmp=tmp, key=KEY, environ=self.environ)
        self.assert_only_key(env, "MOONSHOT_API_KEY")
        self.assertEqual(env["KIMI_CODE_HOME"], str(kimi_home))
        self.assertTrue(Path(env["HOME"]).is_relative_to(run))
        args = r.command("task", skills)
        self.assertIn("--skills-dir", args)
        self.assertEqual(args[args.index("-m") + 1], km.ALIAS)

    def test_effort_and_prompt_limits(self):
        with self.assertRaises(ProtocolError):
            self.runner("kimi", reasoning_effort="medium")
        r = self.runner("kimi")
        ws = self.tmp / "ws"
        ws.mkdir()
        with self.assertRaises(ProtocolError):
            r.run(workspace=ws, prompt="x" * (km.PROMPT_MAX_CHARS + 1))


class DeepseekTests(Base):
    def test_overlay_and_environment(self):
        r = self.runner("deepseek")
        run, ws = self.tmp / "run", self.tmp / "ws"
        run.mkdir()
        ws.mkdir()
        dsh_home, os_home, tmp, patch = r.prepare_home(run, ws)
        text = patch.read_text()
        self.assertNotIn(KEY, text)
        self.assertIn('"apiKeyEnv": "DEEPSEEK_API_KEY"', text)
        for row in ("tool-bash", "tool-fs", "tool-web", "agent-instructions", "otel"):
            self.assertIn("- id: %s\n  disabled: true" % row, text)
        self.assertIn(json.dumps(str(ds.SHIM))[1:-1], text)
        env = ds.child_environment(os_home=os_home, dsh_home=dsh_home, tmp=tmp, key=KEY, environ=self.environ)
        self.assert_only_key(env, "DEEPSEEK_API_KEY")
        self.assertEqual(env["DSH_HOME"], str(dsh_home))
        self.assertEqual(r.command(patch)[1:], ["--profile", "headless", "--patch", str(patch), "--json"])

    def test_refused_unavailable_downgrade(self):
        audit = {"status": "rejected_observed_activity", "disallowed_tool_calls": ["bash"], "tools_sent_to_model": [],
                 "warnings": [], "context_errors": [], "errors": []}
        out = {"tool_calls": [{"callId": "1", "tool": "bash"}],
               "tool_calls_results": [{"callId": "1", "status": "error", "result": 'Error: unknown tool "bash"'}]}
        ds.refused_unavailable_downgrade(audit, out)
        self.assertEqual(audit["status"], "admissible")

    def test_shim_answers_probe_without_starting_server(self):
        inp = io.BytesIO((json.dumps({"jsonrpc": "2.0", "id": 1, "method": "server/discover"}) + "\n").encode())
        out, err = io.BytesIO(), io.StringIO()
        self.assertEqual(dsh_mcp_shim.main(["--", "does-not-exist"], inp, out, err), 0)
        self.assertIn(b"Unsupported MCP method", out.getvalue())


class GeminiTests(Base):
    def test_settings_and_environment(self):
        r = self.runner("gemini")
        run, ws = self.tmp / "run", self.tmp / "ws"
        run.mkdir()
        ws.mkdir()
        gemini_home, os_home, tmp, path = r.prepare_home(run, ws)
        settings = json.loads(path.read_text())
        self.assertEqual(settings["tools"]["core"], ["mcp_%s_%s" % (SERVER, t) for t in TOOLS])
        self.assertIn("run_shell_command", settings["tools"]["exclude"])
        self.assertFalse(settings["skills"]["enabled"])
        self.assertEqual(settings["security"]["auth"]["selectedType"], "gemini-api-key")
        self.assertEqual(settings["mcpServers"][SERVER]["args"][0], gm.GEMINI_MCP_SERVER)
        self.assertEqual(settings["modelConfigs"]["customOverrides"][0]["modelConfig"]["generateContentConfig"]
                         ["thinkingConfig"]["thinkingLevel"], "MEDIUM")
        self.assertNotIn(KEY, path.read_text())
        env = gm.child_environment(os_home=os_home, gemini_home=gemini_home, tmp=tmp, run_dir=run,
                                   relay_url="http://127.0.0.1:1", key=KEY, environ=self.environ)
        self.assert_only_key(env, "GEMINI_API_KEY")
        self.assertEqual(env["GOOGLE_GEMINI_BASE_URL"], "http://127.0.0.1:1")
        self.assertEqual(env["HTTPS_PROXY"], "http://127.0.0.1:1")

    def test_list_wrap(self):
        self.assertEqual(json.loads(gemini_mcp.wrap('[{"a": 1}]')), {"entries": [{"a": 1}]})
        self.assertEqual(gemini_mcp.wrap('{"a": 1}'), '{"a": 1}')

    def test_server_alias_without_underscore(self):
        with self.assertRaises(ProtocolError):
            gm.render_settings(model="m", effort="medium", mcp_servers={"a_b": {"enabled_tools": []}}, cwd=self.tmp)


class _Upstream(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        type(self).seen.append({"auth": self.headers.get("Authorization"), "body": json.loads(body)})
        data = json.dumps({"content": [], "usage": {"input_tokens": 3, "output_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class ThirdPartyTests(Base):
    def test_environment_has_no_real_key(self):
        for agent in ("cc-deepseek", "cc-kimi", "cc-gemini", "cc-gpt61sol", "cc-luna"):
            r = self.runner(agent)
            env, cfg_dir = r.cli_environment(self.tmp / agent, "http://127.0.0.1:9")
            self.assert_only_key(env, "ANTHROPIC_AUTH_TOKEN")
            self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], cct.DUMMY_TOKEN)
            self.assertNotIn(KEY, json.dumps(env))
            self.assertEqual(env["ANTHROPIC_MODEL"], B.cli_model(B.agent_config(agent)))
            self.assertTrue(cfg_dir.is_relative_to(self.tmp / agent))
            args = r.command(self.tmp / "mcp.json", None)
            self.assertNotIn("--system-prompt", args)
            self.assertEqual(r._model_for_ledger(), B.agent_config(agent)["upstream_model"])
        env, _ = self.runner("cc-luna").cli_environment(self.tmp / "x", "http://127.0.0.1:9")
        self.assertEqual(env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], "272000")

    def test_relay_injects_key_enforces_effort_and_model(self):
        _Upstream.seen = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        import requests
        try:
            relay = cct.AnthropicRelay(upstream="http://127.0.0.1:%d" % server.server_address[1],
                                       capture_path=self.tmp / "cap.jsonl.gz", key=KEY, auth_header="authorization_bearer",
                                       expected_model="deepseek-flash", effort="high")
            with relay:
                s = requests.Session()
                s.trust_env = False
                ok = s.post(relay.url + "/v1/messages", json={"model": "deepseek-flash", "messages": []},
                            headers={"Authorization": "Bearer " + cct.DUMMY_TOKEN})
                wrong = s.post(relay.url + "/v1/messages", json={"model": "other", "messages": []},
                               headers={"Authorization": "Bearer " + cct.DUMMY_TOKEN})
                other = s.post(relay.url + "/v1/complete", json={"model": "deepseek-flash"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(wrong.status_code, 400)
            self.assertEqual(other.status_code, 404)
            self.assertEqual(len(_Upstream.seen), 1)
            self.assertEqual(_Upstream.seen[0]["auth"], "Bearer " + KEY)
            self.assertEqual(_Upstream.seen[0]["body"]["output_config"]["effort"], "high")
            rows = cct.read_capture(self.tmp / "cap.jsonl.gz")
            self.assertNotIn(KEY, json.dumps(rows))
            audit = cct.audit_capture(rows, expected_model="deepseek-flash", expected_effort="high", allowed_tools=[])
            self.assertIn("relay_refused_requests:2", audit["errors"])
            usage, n = cct.usage_from_capture(rows)
            self.assertEqual((usage, n), ({"input_tokens": 3, "output_tokens": 2}, 1))
        finally:
            server.shutdown()
            server.server_close()

    def test_signature_restore(self):
        body = {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "a"}, {"type": "tool_use", "id": "b"}]}]}
        out, restored, missing = cct._restore_tool_signatures(body, {"a": "SIG"})
        self.assertEqual((restored, missing), (1, 1))
        self.assertEqual(out["messages"][0]["content"][0]["provider_specific_fields"]["signature"], "SIG")

    def test_gateway_config_and_litellm_yaml(self):
        from her_bench.builders import litellm_gateway as lg
        cfg = lg.render_config(model_alias="gpt-6-luna", provider_model="openai/gpt-6-luna",
                               api_base="http://127.0.0.1:1", key_env="OPENAI_API_KEY")
        self.assertIn("api_key: os.environ/OPENAI_API_KEY", cfg)
        self.assertNotIn(KEY, cfg)
        rows = [{"kind": "api", "path": "/chat/completions", "status": 200, "request": {"model": "gpt-6-luna"},
                 "response_raw": json.dumps({"usage": {"prompt_tokens": 10, "completion_tokens": 4,
                                                       "prompt_tokens_details": {"cached_tokens": 6}}})}]
        usage, n = lg.openai_usage(rows)
        self.assertEqual(usage["input_tokens"], 4)
        self.assertEqual(usage["cached_input_tokens"], 6)


class RegistryTests(Base):
    def test_make_builder_and_prompt_suffix(self):
        from her_bench.evolution_native import NativeBuilder
        b = B.make_builder("kimi", ledger=FakeLedger(), audit_root=self.tmp / "a", profile=PROFILE, binary=self.binary)
        self.assertIsInstance(b, NativeBuilder)
        self.assertEqual((b.model, b.effort, b.interface), ("kimi-k3", "high", "interface.json"))
        self.assertEqual(b.resources["wall_seconds"], 7200)  # per-agent edit time override
        self.assertIn("/inputs/PLATFORM_FACTS.txt", B.prompt_suffix("claude-code"))
        self.assertIn("apply_patch", B.prompt_suffix("codex"))
        self.assertNotIn("apply_patch", B.prompt_suffix("gemini"))
        b2 = B.make_builder("cc-gemini", ledger=FakeLedger(), audit_root=self.tmp / "b", profile=PROFILE, binary=self.binary)
        self.assertEqual(b2.model, "gemini-3.8-flash[1m]")

    def test_runner_factory_matches_native_builder_kwargs(self):
        make = B.runner_factory("gemini", environ=self.environ)
        r = make(binary=self.binary, model="gemini-3.8-flash", reasoning_effort="medium", ledger=FakeLedger(),
                 audit_root=self.tmp / "c", permission_profile=":read-only", timeout_seconds=100,
                 tool_profile="bounded_mcp", mcp_servers=mcp_servers())
        self.assertEqual(r.allowed_tools(), ["mcp_mrhbench_%s" % t for t in TOOLS])


if __name__ == "__main__":
    unittest.main()
