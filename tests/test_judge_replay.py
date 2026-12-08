"""Offline replay of stored judgments: ``judge.revalidate`` must reproduce every stored grade, cap and gate.

Set ``HERBENCH_JUDGE_FIXTURES`` to a directory of finished task runs (each with ``evidence.json``, ``judge/``,
``judge_calls/``, ``execution/``, ``public/`` and ``judge_run_result.json``). The unit's checks spec is read from
``$HERBENCH_JUDGE_CHECKS/<run>.checks.json``, ``<fixtures>/<run>.checks.json`` or ``<run>/checks.json`` (a checks.json
file with a "checks" list). No model call is made. Skipped when the variable is unset.
"""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from her_bench import judge
from her_bench.io import read_json
from her_bench.stage_controller import output_inventory_for_run

FIXTURES = os.environ.get("HERBENCH_JUDGE_FIXTURES")
CHECKS = os.environ.get("HERBENCH_JUDGE_CHECKS")


def _runs():
    root = Path(FIXTURES)
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "judge_run_result.json").is_file())


def _checks_spec(run):
    for candidate in ([Path(CHECKS) / (run.name + ".checks.json")] if CHECKS else []) + [
            run.parent / (run.name + ".checks.json"), run / "checks.json"]:
        if candidate.is_file():
            return read_json(candidate)["checks"]
    return None


def _caps(value):
    """controller_caps without its human-readable rule label."""
    if not isinstance(value, dict):
        return value
    return {k: v for k, v in value.items() if k not in ("rule", "placeholder_rule")}


@unittest.skipUnless(FIXTURES, "HERBENCH_JUDGE_FIXTURES not set")
class JudgeReplay(unittest.TestCase):
    def test_revalidate_reproduces_stored_results(self):
        runs = _runs()
        self.assertTrue(runs, "no fixture runs found")
        for run in runs:
            with self.subTest(run=run.name):
                spec = _checks_spec(run)
                if spec is None:
                    self.skipTest("no checks spec for " + run.name)
                stored = read_json(run / "judge_run_result.json")
                got = judge.revalidate(run, spec)
                self.assertEqual(got["status"], stored["status"])
                self.assertEqual(got.get("quality"), stored.get("quality"))
                self.assertEqual(got.get("dimension_scores"), stored.get("dimension_scores"))
                self.assertEqual(got.get("uncapped_dimension_scores"), stored.get("uncapped_dimension_scores"))
                self.assertEqual(got.get("uncapped_quality"), stored.get("uncapped_quality"))
                self.assertEqual(_caps(got.get("controller_caps")), _caps(stored.get("controller_caps")))
                self.assertEqual(got.get("gates"), stored.get("gates", stored.get("v38_gates")))
                for key in ("judgment", "feedback", "evidence_inventory_hash", "public_evidence_inventory_hash",
                            "rubric_hash", "native_rubric_hash", "judge_version"):
                    self.assertEqual(got.get(key), stored.get(key), key)

    def test_prompt_is_rebuilt_byte_identically(self):
        for run in _runs():
            with self.subTest(run=run.name):
                spec = _checks_spec(run)
                if spec is None:
                    self.skipTest("no checks spec for " + run.name)
                task = read_json(run / "public/task.json")
                tmp = Path(tempfile.mkdtemp(prefix="judge-prompt-"))
                try:
                    judge.run_judge(runner=None, task_id=task["task_id"], task_type=task["task_type"],
                                    records=read_json(run / "evidence.json"), output=tmp / "judge",
                                    controller_output_inventory=output_inventory_for_run(task["task_type"], run / "execution"),
                                    run_dir=run / "execution", checks_spec=spec, dry_run=True)
                    self.assertEqual((tmp / "judge/prompt.txt").read_bytes(), (run / "judge/prompt.txt").read_bytes())
                    built = read_json(tmp / "judge/evidence_manifest.json")
                    stored = read_json(run / "judge/evidence_manifest.json")
                    self.assertEqual(built["records"], stored["records"])
                    self.assertEqual(built["listed_evidence_ids"], stored["listed_evidence_ids"])
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
