"""Offline checks of task image resolution, task image build contexts and the literature fetch report."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from her_bench import images, literature, run_task
from her_bench.io import ProtocolError, file_hash

IMAGE_ID = "sha256:" + "ab" * 32


class ImageResolution(unittest.TestCase):
    def test_tag_resolves_to_frozen_id(self):
        done = mock.Mock(returncode=0, stdout=IMAGE_ID + "\n")
        with mock.patch("subprocess.run", return_value=done) as run:
            self.assertEqual(run_task.resolve_image_id("her-bench/x:latest"), IMAGE_ID)
        self.assertIn("her-bench/x:latest", run.call_args[0][0])

    def test_missing_image_is_reported(self):
        with mock.patch("subprocess.run", return_value=mock.Mock(returncode=1, stdout="")):
            with self.assertRaises(ProtocolError):
                run_task.resolve_image_id("her-bench/missing:latest")


class TaskImageContext(unittest.TestCase):
    def test_constraints_file_reaches_the_build_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "images" / "k"
            src.mkdir(parents=True)
            (src / "Dockerfile").write_text("FROM python:3.12-slim\nRUN true\n", encoding="utf8")
            (src / "requirements.txt").write_text("numpy\n", encoding="utf8")
            (src / "constraints.txt").write_text("numpy==2.3.3\n", encoding="utf8")
            (src / ".dockerignore").write_text("*\n!Dockerfile\n!requirements.txt\n", encoding="utf8")
            seen = {}

            def fake_build(ctx, tag):
                seen["ignore"] = (ctx / ".dockerignore").read_text(encoding="utf8").splitlines()
                seen["dockerfile"] = (ctx / "Dockerfile").read_text(encoding="utf8")
                return 0, ""

            with mock.patch.object(images, "_build", fake_build):
                self.assertTrue(images.build_task(tmp, "k")["ok"])
        self.assertEqual(seen["ignore"][-1], "!constraints.txt")
        self.assertIn("COPY constraints.txt", seen["dockerfile"])


def _release_package(root, split):
    """A minimal task package in the layout of the data release (split "search" or "test")."""
    pkg = Path(root) / "package"
    (pkg / "assets").mkdir(parents=True)
    (pkg / "private").mkdir()
    (pkg / "assets" / "task.md").write_text("Do the task.\n", encoding="utf8")
    (pkg / "private" / "reference.md").write_text("Grading notes.\n", encoding="utf8")
    task = {"schema_version": "0.1", "task_id": "task-x", "task_type": "IDEA", "paper_id": "paper-x", "split": split,
            "public": {"task_id": "task-x", "task_type": "IDEA", "prompt": "Write a proposal.", "inputs": ["input-000"],
                       "output_contract": {}, "resources": {}, "tools": [], "public_rubric": {}},
            "private": {},
            "assets": [{"asset_id": "input-000", "path": "assets/task.md", "visibility": "public",
                        "sha256": file_hash(pkg / "assets" / "task.md")},
                       {"asset_id": "private-000", "path": "private/reference.md", "visibility": "private",
                        "sha256": file_hash(pkg / "private" / "reference.md")}]}
    (pkg / "task.json").write_text(json.dumps(task), encoding="utf8")
    return pkg


class ReleasedPackageExport(unittest.TestCase):
    def test_both_splits_export_their_public_view_only(self):
        from her_bench.materials import executor_audience, export_task, load_task
        for split in ("search", "test"):
            with self.subTest(split=split), tempfile.TemporaryDirectory() as tmp:
                pkg = _release_package(tmp, split)
                task = load_task(pkg / "task.json")
                export_task(task, pkg, Path(tmp) / "public", audience=executor_audience(task))
                exported = sorted(p.relative_to(Path(tmp) / "public").as_posix()
                                  for p in (Path(tmp) / "public").rglob("*") if p.is_file())
                self.assertEqual(exported, ["assets/task.md", "task.json"])
                other = "hidden_executor" if split == "search" else "search_executor"
                with self.assertRaises(ProtocolError):
                    export_task(task, pkg, Path(tmp) / "other", audience=other)


class JudgeRunnerConstruction(unittest.TestCase):
    def test_roles_give_a_runner_that_run_judge_can_bound(self):
        from her_bench import judge
        from her_bench.costs import CallLedger
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "claude"
            binary.write_text("", encoding="utf8")
            roles = {"claude_binary": str(binary), "judge": {"model": "claude-opus-5-5", "effort": "medium"},
                     "executor": {"model": "claude-haiku-5-5", "effort": "low"}}
            runner = judge.judge_runner_from_roles(roles, Path(tmp) / "calls", CallLedger(Path(tmp) / "ledger"))
            servers = {judge.SERVER_NAME: {"command": "python", "args": ["judge_mcp.py"], "enabled_tools": list(judge.TOOL_NAMES)}}
            bounded = judge.bounded_runner(runner, servers)
            self.assertEqual((bounded.model, bounded.effort), ("claude-opus-5-5", "medium"))
            self.assertTrue(all(t.startswith("mcp__%s__" % judge.SERVER_NAME) for t in bounded.allowed_tools()))

    def test_run_task_reaches_the_judge(self):
        from her_bench import judge
        seen = {}

        def fake_run_judge(*, runner, **kw):
            seen["runner"] = runner
            return {"status": "scored"}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(judge, "run_judge", fake_run_judge), \
                mock.patch.object(run_task, "output_inventory_for_run", lambda *a: None):
            binary = Path(tmp) / "claude"
            binary.write_text("", encoding="utf8")
            roles = {"claude_binary": str(binary), "judge": {"model": "claude-opus-5-5", "effort": "medium"}}
            data = mock.Mock(checks=[])
            from her_bench.costs import CallLedger
            out = run_task._judge({"task_id": "t", "task_type": "IDEA"}, data, [], Path(tmp) / "out", Path(tmp),
                                  roles, CallLedger(Path(tmp) / "ledger"))
        self.assertEqual(out, {"status": "scored"})
        self.assertIsInstance(seen["runner"], judge.JudgeRunner)


class JudgeEnvironment(unittest.TestCase):
    def test_only_the_anthropic_key_reaches_the_cli(self):
        from her_bench.claude_transport import child_environment
        env = {"PATH": "/bin", "ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "o", "GEMINI_API_KEY": "g",
               "MOONSHOT_API_KEY": "m", "DEEPSEEK_API_KEY": "d", "AWS_SECRET_ACCESS_KEY": "s", "GITHUB_TOKEN": "t",
               "CLAUDE_CODE_ENTRYPOINT": "x", "ANTHROPIC_BASE_URL": "u"}
        with mock.patch.dict("os.environ", env, clear=True):
            child, removed = child_environment()
        self.assertEqual(child["ANTHROPIC_API_KEY"], "a")
        self.assertEqual(child["PATH"], "/bin")
        self.assertFalse(set(child) & (set(env) - {"PATH", "ANTHROPIC_API_KEY"}))
        self.assertIn("OPENAI_API_KEY", removed)


class FetchReport(unittest.TestCase):
    def test_redownloaded_file_is_accepted_only_when_listed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "a" / "doc.html"
            f.parent.mkdir()
            f.write_text("re-rendered page", encoding="utf8")
            recorded = "0" * 64
            self.assertTrue(literature.pinned_source_ok(root, "a/doc.html", f, file_hash(f)))
            self.assertFalse(literature.pinned_source_ok(root, "a/doc.html", f, recorded))
            literature._FETCH_REPORTS.clear()
            (root / "fetch_report.json").write_text(json.dumps(
                {"mismatch": {"a/doc.html": {"recorded": recorded, "fetched": file_hash(f)}}}), encoding="utf8")
            self.assertTrue(literature.pinned_source_ok(root, "a/doc.html", f, recorded))
            self.assertFalse(literature.pinned_source_ok(root, "a/doc.html", f, "1" * 64))
            literature._FETCH_REPORTS.clear()


if __name__ == "__main__":
    unittest.main()
