"""Evaluate one harness package on one benchmark task.

Flow: export the public task view -> run the package in a fresh container (executor calls through the broker) ->
collect artifacts -> controller output checks -> judge evidence -> LLM judge -> controller scoring rules.

A harness-caused failure (crash, deadline, invalid submission, artifact quota, oversize output) is still judged on
the evidence that exists: a clearly labelled controller record replaces the missing submission in a separate
judge-input view, and the judge is told the failure is the harness's own. Platform failures and runs whose executor
hit a provider rate limit are not judged.

Usage: python -m her_bench.run_task <task_dir> <out_root> --harness-package DIR --harness-tree-sha SHA
       [--roles FILE] [--data-root DIR]
Prints RESULT {json}.
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

from . import judge
from .anthropic_transport import AnthropicMessagesTransport
from .costs import CallLedger
from .io import ProtocolError, file_hash, read_json, write_json
from .library import SharedLibraryService
from .materials import executor_audience, export_task, load_task
from .output_checks import run_checks
from .packages import check_package, is_rate_limited, tree_hash, write_json as write_readable
from .schema_checks import validate_application_schema
from .artifact_policy import collection_policy
from .container_executor import run_container_harness
from .judging import evidence_record
from .literature_judge_evidence import build_literature_judge_evidence
from .stage_controller import evidence_for_run, output_inventory_for_run

ROOT = Path(__file__).resolve().parent
DEFAULT_ROLES = ROOT / "configs" / "roles.json"
LIT_MAX_DOCUMENTS = 2000
LIT_MAX_CHARS = 150_000_000

HARNESS_FAILURE_MARKERS = (
    "Harness reported failure", "Task wall deadline exhausted", "Task deadline exhausted during collection",
    "Artifact changed between submission and collection", "Artifact export failed",
    "Submission requires status/content/artifacts/omissions", "Invalid submission status/content", "Omissions must be text list",
    "Reserved or ambiguous worker path", "Worker path must be normalized and relative", "Invalid worker-relative path",
    "Duplicate artifact", "Artifact fields invalid", "Invalid artifacts list",
    "Artifact hash operation [hash_mismatch]", "Artifact hash operation [declared_entry_limit_exceeded]",
    "Artifact hash operation [invalid_declared_sha256]", "Artifact hash operation [not_found]",
    "Artifact hash operation [unsafe_path]", "Artifact hash operation [unsafe_file_type_or_link]",
    "Artifact hash operation [byte_limit_exceeded]", "Artifact hash operation [file_changed_during_hash]",
    "Artifact hash operation [access_denied]",
    "RPC envelope exceeds limit", "Invalid RPC envelope")
AMBIGUOUS_SESSION_MESSAGE = "Container session unavailable or deadline exhausted"
DEADLINE_SLACK_SECONDS = 5.0


# ----------------------------------------------------------------------------- task data
class TaskData:
    """One released task: ``<data_root>/tasks/<split>/<key>/`` (see the data release layout)."""

    def __init__(self, task_dir, data_root=None):
        self.dir = Path(task_dir).resolve(strict=True)
        self.key = self.dir.name
        self.data_root = Path(data_root).resolve() if data_root else self.dir.parents[2]
        self.package = self.dir / "package"
        self.checks = read_json(self.dir / "checks.json")["checks"]
        cfg = self.dir / "lit_corpus_configuration.json"
        self.lit = read_json(cfg) if cfg.is_file() else None

    def library(self):
        if self.lit is None:
            return None
        root = self.data_root / "library"
        corpus = self.lit["corpus"]
        if file_hash(root / corpus) != self.lit["corpus_sha256"]:
            raise ProtocolError("Literature corpus changed")
        return SharedLibraryService(root, self.lit["cutoff"], self.lit["excluded_papers"],
                                    excluded_aliases=self.lit["excluded_aliases"], corpus_file=corpus)

    def library_ref(self):
        return None if self.lit is None else (str(self.data_root / "library"), self.lit["corpus"])

    def local_image(self):
        """Image id (sha256:...) of the locally built image for this task (``python -m her_bench.images tasks``)."""
        if getattr(self, "_local_image", None) is None:
            self._local_image = resolve_image_id("her-bench/%s:latest" % self.key.lower())
        return self._local_image


def resolve_image_id(tag):
    """Docker image id (``sha256:<64 hex>``) of a local tag; the container layer only accepts frozen ids."""
    import re
    import subprocess
    p = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", tag], capture_output=True, text=True)
    image_id = p.stdout.strip()
    if p.returncode or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ProtocolError("Docker image %s not found; build it first with python -m her_bench.images tasks" % tag)
    return image_id


# ----------------------------------------------------------------------------- failure attribution
def _deadline_reached(execution):
    """True if the run's last platform event is at (or after) the task wall deadline recorded in failure.json."""
    execution = Path(execution)
    try:
        expires = read_json(execution / "failure.json")["budget"]["expires_at"]
        last = None
        for line in (execution / "platform.jsonl").read_text(encoding="utf8").splitlines():
            if line.strip():
                last = json.loads(line).get("time_utc") or last
        t = datetime.datetime.fromisoformat(last.replace("Z", "+00:00")).timestamp()
    except Exception:
        return False
    return t >= expires - DEADLINE_SLACK_SECONDS


def _broker_read_overflow(execution):
    """A failed read of a /work/.broker/ file that hit the byte limit: the harness wrote an oversize request or submission."""
    for f in Path(execution).rglob("*-read_failed.json"):
        try:
            rec = json.loads(f.read_text(encoding="utf8"))
            if (str(rec.get("path", "")).startswith("/work/.broker/") and rec.get("output_limited") is True
                    and not rec.get("timed_out")):
                return True
        except Exception:
            continue
    return False


def _cpu_output_overflow(execution):
    """A cpu.run started by the harness printed more than the output cap, so the container was ended."""
    for f in Path(execution).rglob("rpc-*.json"):
        try:
            rec = json.loads(f.read_text(encoding="utf8"))
            req, res = rec.get("request") or {}, rec.get("response") or {}
            if (req.get("operation") == "tool" and (req.get("arguments") or {}).get("name") == "cpu.run"
                    and isinstance(res.get("value"), dict) and res["value"].get("output_limited") is True):
                return True
        except Exception:
            continue
    return False


def harness_caused(exc_text, execution=None):
    """Harness-caused failures are judged; platform failures are not. The container session raises one message both
    when the task deadline is exhausted (harness: too slow) and when the session dies (platform); it counts as
    harness-caused only if the recorded deadline was actually reached or the harness's own output overflowed."""
    if any(m in exc_text for m in HARNESS_FAILURE_MARKERS):
        return True
    if "[Errno 36] File name too long" in exc_text and "/execution/artifacts/" in exc_text.replace("\\", "/"):
        return True
    if AMBIGUOUS_SESSION_MESSAGE in exc_text and execution is not None and _cpu_output_overflow(execution):
        return True
    if "Container binary read failed" in exc_text and execution is not None and _broker_read_overflow(execution):
        return True
    return AMBIGUOUS_SESSION_MESSAGE in exc_text and execution is not None and _deadline_reached(execution)


def _failed_view(execution, view_dir, exc_text):
    """Judge-input copy of execution/ with labelled controller records where the harness produced none."""
    shutil.copytree(execution, view_dir)
    failure = read_json(execution / "failure.json") if (execution / "failure.json").is_file() else {}
    note = "controller: no valid submission; the harness failed before completing the task (%s)" % exc_text[:400]
    if not (view_dir / "submission.json").is_file():
        write_json(view_dir / "submission.json", {"status": "failed", "content": {}, "artifacts": [], "omissions": [note],
                                                   "controller_synthesized": True, "note": note})
    if not (view_dir / "run.json").is_file():
        write_json(view_dir / "run.json", {"status": "harness_failed_no_completed_submission", "budget": failure.get("budget"),
                                            "task_elapsed_seconds": None, "controller_synthesized": True, "formal": False})
    if not (view_dir / "artifact_inventory.json").is_file():
        write_json(view_dir / "artifact_inventory.json", {"files": [], "controller_synthesized": True,
                                                           "note": "artifacts were not collected (harness failure)"})
    (view_dir / "artifacts").mkdir(exist_ok=True)
    return view_dir


# ----------------------------------------------------------------------------- run
def _roles(path):
    roles = read_json(Path(path))
    for role in ("executor", "judge"):
        spec = roles.get(role)
        if not isinstance(spec, dict) or not isinstance(spec.get("model"), str) or spec.get("effort") not in {"low", "medium", "high", "xhigh", "max"}:
            raise ProtocolError("Role configuration lacks model/effort for " + role)
    return roles


def _judge(task, data, records, output, execution_view, roles, ledger):
    try:
        runner = judge.judge_runner_from_roles(roles, output / "judge_calls", ledger)
        return judge.run_judge(runner=runner, task_id=task["task_id"], task_type=task["task_type"], records=records,
                               output=output / "judge", run_dir=execution_view, checks_spec=data.checks,
                               controller_output_inventory=output_inventory_for_run(task["task_type"], execution_view))
    except Exception as exc:
        return {"status": "judge_attempt_failed", "error_type": type(exc).__name__, "message": str(exc)[:500]}


def _evidence(task, data, output, execution_view, literature, view, extra=()):
    records = evidence_for_run(task, data.package, output / "public", execution_view)
    if literature is not None:
        records.extend(build_literature_judge_evidence(literature, allow_incomplete=True, max_documents=LIT_MAX_DOCUMENTS,
                                                       max_total_chars=LIT_MAX_CHARS))
    checks = run_checks(data.checks, execution_view / "artifacts", output / "public", image_id=data.local_image(),
                        library=data.library_ref())
    write_json(output / "output_checks.json", checks, exclusive=True)
    records.append(evidence_record("controller-output-checks", "program_check", json.dumps(checks, ensure_ascii=False, indent=1)))
    records.append(judge.summary_record(output / "execution"))
    records.extend(extra)
    write_json(output / "evidence.json", records)
    return records, checks


def _row(task, output, status, checks, verdict, **extra):
    return {"task_type": task["task_type"], "task_id": task["task_id"], "submission_status": status,
            "checks_hard_failed": checks["hard_failed"] if checks else None,
            "checks_flags": checks["flags_raised"] if checks else None,
            "judge_status": verdict.get("status"), "quality": verdict.get("quality"),
            "dimension_scores": verdict.get("dimension_scores"), "judge_version": verdict.get("judge_version"),
            "output": str(output), **extra}


def run_task(data, package_dir, manifest, output, roles):
    output = Path(output)
    task = load_task(data.package / "task.json")
    validate_application_schema(task["public"]["output_contract"])
    collection = collection_policy(task["public"]["resources"])
    output.mkdir(parents=True)
    write_json(output / "controller_environment.json", {"python": sys.version, "roles": roles})
    export_task(task, data.package, output / "public", audience=executor_audience(task))
    view = read_json(output / "public/task.json")
    literature = data.library()
    ledger = CallLedger(output / "calls")
    provider = AnthropicMessagesTransport(model=roles["executor"]["model"], effort=roles["executor"]["effort"], ledger=ledger,
                                          audit_root=output / "executor_calls",
                                          timeout_seconds=view["resources"]["execution_budget"]["wall_seconds"])
    try:
        submission = run_container_harness(harness_package=package_dir, package_manifest=manifest, public_root=output / "public",
                                           image_id=view["resources"]["image_id"], local_image=data.local_image(),
                                           provider=provider, output=output / "execution", literature=literature,
                                           max_artifact_bytes=collection["max_total_bytes"], max_artifact_files=collection["max_entries"])
    except Exception as exc:
        text = "%s: %s" % (type(exc).__name__, str(exc)[:500])
        limited = any(is_rate_limited(a) for a in ledger.read_all())
        if (output / "execution/failure.json").is_file() and harness_caused(text, output / "execution") and not limited:
            view_dir = _failed_view(output / "execution", output / "judge_input_execution", text)
            records, checks = _evidence(task, data, output, view_dir, literature, view, extra=[judge.harness_failure_record(text)])
            verdict = _judge(task, data, records, output, view_dir, roles, ledger)
            write_json(output / "judge_run_result.json", verdict)
            return _row(task, output, "harness_failed", checks, verdict, harness_failure=text)
        return {"task_type": task["task_type"], "task_id": task["task_id"], "status": "stage_failed", "error": text,
                "executor_rate_limited": limited, "output": str(output)}
    records, checks = _evidence(task, data, output, output / "execution", literature, view)
    if any(is_rate_limited(a) for a in ledger.read_all()):
        verdict = {"status": "not_judged_executor_rate_limited",
                   "note": "the executor hit a provider rate limit; the partial run is a platform outcome and is not scored"}
    else:
        verdict = _judge(task, data, records, output, output / "execution", roles, ledger)
    write_json(output / "judge_run_result.json", verdict)
    return _row(task, output, submission["status"], checks, verdict)


def evaluate(task_dir, out_root, package_dir, expected_tree, roles_path=DEFAULT_ROLES, data_root=None):
    data = TaskData(task_dir, data_root)
    package_dir = Path(package_dir)
    manifest = check_package(package_dir)
    if tree_hash(package_dir) != expected_tree:
        raise ProtocolError("Harness package tree hash mismatch")
    roles = _roles(roles_path)
    out = Path(out_root) / data.key
    try:
        row = run_task(data, package_dir, manifest, out, roles)
    finally:
        if out.is_dir():
            write_readable(out / "harness_package.json", {"tree_hash": expected_tree, "files": manifest})
    row.update(task_key=data.key, harness_tree_hash=expected_tree)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task_dir")
    ap.add_argument("out_root")
    ap.add_argument("--harness-package", required=True)
    ap.add_argument("--harness-tree-sha", required=True)
    ap.add_argument("--roles", default=str(DEFAULT_ROLES))
    ap.add_argument("--data-root")
    a = ap.parse_args(argv)
    try:
        row = evaluate(a.task_dir, a.out_root, a.harness_package, a.harness_tree_sha, a.roles, a.data_root)
    except Exception as exc:
        row = {"task_dir": a.task_dir, "status": "stage_failed", "error": "%s: %s" % (type(exc).__name__, str(exc)[:500])}
    print("RESULT " + json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
