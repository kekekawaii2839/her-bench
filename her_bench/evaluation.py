"""Evaluation of one harness version on a task list, failure classification, public-feedback gates, aggregation.

* ``VersionEvaluator`` runs one OS process per task (``her_bench.run_task``), several in parallel, with claim
  files (``<out>/<key>.claim``). No new task starts after a provider rate limit is seen; rerun to resume.
* ``classify`` separates scored runs from platform failures and judge non-scores (excluded from the aggregate).
  Harness-caused failures are judged and scored normally.
* ``postprocess`` gates a scored judgment before it reaches the builder: the judgment equals the judge's same-turn
  candidate, every feedback reference points to public evidence, and only whitelisted fields are exported.
* ``complete_scores`` reruns platform-interrupted executions and re-judges judge non-scores on the same evidence (at
  most twice), so that a version is complete only when (almost) every task has a score.
* ``aggregate_version`` averages tasks within a paper, papers within a task type, the two writing types into WRITE,
  and the four modules equally. With ``missing_deliverable_zero`` (the reporting rule), a scored run whose required
  deliverables are missing or placeholders counts as 0.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys
import threading

from .io import ProtocolError, file_hash, read_json
from .packages import write_json, is_rate_limited
from .costs import CallLedger, dollars, tokens

PY = sys.executable


def run_calls(run_dir):
    """Journal records of every model call made inside one task run directory."""
    out = []
    for d in Path(run_dir).rglob("calls"):
        if d.is_dir():
            out.extend(CallLedger(d).read_all())
    return out


def summarise_calls(attempts):
    """Calls, tokens, wall time and list-price USD by role."""
    by_role, usage = {}, {}
    total = {"calls": 0, "calls_without_usage": 0, "wall_seconds": 0.0, "usd": 0.0}
    for a in attempts:
        r = by_role.setdefault(a.get("role", "?"), {"calls": 0, "usd": 0.0})
        r["calls"] += 1
        total["calls"] += 1
        total["wall_seconds"] += a.get("wall_seconds") or 0
        if a.get("usage") is None:
            total["calls_without_usage"] += 1
        else:
            for k, v in tokens(a).items():
                usage[k] = usage.get(k, 0) + v
        usd = dollars(a)
        if usd is not None:
            r["usd"] += usd
            total["usd"] += usd
    return {**total, "by_role": by_role, "usage": usage}


def missing_deliverable(run_dir, checks_spec):
    """Reporting rule: required deliverables missing (the 'files' check failed) or a required deliverable is a placeholder."""
    from .controller_rules import detect
    run_dir = Path(run_dir)
    oc = run_dir / "output_checks.json"
    if not oc.is_file():
        return None
    files = next((x for x in read_json(oc).get("results", []) if x.get("id") == "files"), None)
    if files is not None and not files.get("passed"):
        return "absent"
    exe = run_dir / "judge_input_execution" if (run_dir / "judge_input_execution").is_dir() else run_dir / "execution"
    if checks_spec and detect(exe / "artifacts", checks_spec):
        return "placeholder"
    return False


# ---- classification ---------------------------------------------------------------------------------------------


def classify(row, judge_result, task_calls=()):
    """-> (category, included). 'scored' and 'scored_harness_failure' are included; everything else is excluded."""
    rl = any(is_rate_limited(a) for a in task_calls)
    if row is None:
        return "platform_interrupted", False
    status = row.get("status")
    if status in ("no_result", "interrupted"):
        return "platform_interrupted", False
    if row.get("executor_rate_limited") or row.get("judge_status") == "not_judged_executor_rate_limited":
        return "platform_rate_limited", False
    if status == "stage_failed":
        return ("platform_rate_limited" if rl else "platform_controller_error"), False
    j = judge_result or {}
    js = j.get("status") or row.get("judge_status")
    msg = (j.get("message") or "") + " " + (j.get("error_type") or "")
    if js == "scored" and j.get("quality") is not None:
        return ("scored_harness_failure" if row.get("submission_status") == "harness_failed" else "scored"), True
    if "429" in msg or "rate limit" in msg.lower() or "provider_rate_limit" in msg or (rl and js == "judge_attempt_failed"):
        return "platform_rate_limited", False
    if "MCP server did not connect" in msg:
        return "platform_mcp_not_connected", False
    if js == "judge_attempt_failed":
        return "judge_attempt_failed", False
    if js == "rejected_by_controller_gate":
        return "rejected_by_controller_gate", False
    return "judge_no_score", False


# ---- short refs + gates ---------------------------------------------------------------------------------------------

def ref_map(events):
    """R<n> = n-th distinct receipt in evidence_read order (the judge's short reference rule)."""
    out = {}
    for e in events:
        if e.get("kind") == "evidence_read" and e["receipt_id"] not in out.values():
            out["R%d" % (len(out) + 1)] = e["receipt_id"]
    return out


def translate_refs(value, mapping):
    if isinstance(value, dict):
        return {k: ([mapping.get(r, r) if isinstance(r, str) and re.fullmatch(r"R\d+", r) else r for r in v]
                    if k == "refs" and isinstance(v, list) else translate_refs(v, mapping)) for k, v in value.items()}
    if isinstance(value, list):
        return [translate_refs(x, mapping) for x in value]
    return value


def feedback_refs(feedback):
    out = []
    for issue in feedback.get("issues", []):
        out.extend(issue.get("refs", []))
    return out


def gate_same_turn(result, candidate, state):
    """(a) translated same-turn candidate must equal the validated result."""
    failures = []
    t = translate_refs(candidate, ref_map(state.get("events", [])))
    if set(candidate) != {"judgment", "feedback"}:
        failures.append("candidate is not the same-turn {judgment, feedback} envelope")
    if result.get("judgment") != t.get("judgment"):
        failures.append("result judgment differs from the translated same-turn candidate")
    if result.get("feedback") != t.get("feedback"):
        failures.append("result feedback differs from the translated same-turn candidate")
    if result.get("same_turn_feedback") is not True:
        failures.append("result not marked same_turn_feedback")
    dims = {k: v.get("score") for k, v in (t.get("judgment", {}).get("dimensions") or {}).items()}
    if result.get("uncapped_dimension_scores", result.get("dimension_scores")) != dims:  # controller caps apply after the judgment
        failures.append("dimension scores differ from the candidate judgment")
    return failures, t


def gate_public_refs(feedback, state, visibility):
    """(b) every feedback ref -> receipt -> evidence record with visibility == 'public'."""
    failures = []
    receipts = state.get("receipts", {})
    for ref in feedback_refs(feedback):
        meta = receipts.get(ref)
        if meta is None:
            failures.append("feedback ref is not a receipt of this judge session: %s" % ref[:16])
        elif visibility.get(meta.get("evidence_id")) != "public":
            failures.append("feedback ref points to a non-public record: %s" % meta.get("evidence_id"))
    return failures


FEEDBACK_ISSUE_FIELDS = ("affected_requirement", "improvement_concern", "observation", "refs")
ROOT_CAUSE_FIELDS = ("status", "explanation")


def whitelist_feedback(feedback):
    """Exact field whitelist; strings/lists of strings only. Anything else (judgment, rationale, private) is dropped."""
    def s(x):
        return x if isinstance(x, str) else None
    issues = []
    for i, issue in enumerate(feedback.get("issues", []) or []):
        row = {k: s(issue.get(k)) for k in FEEDBACK_ISSUE_FIELDS if k != "refs" and s(issue.get(k)) is not None}
        row["refs"] = [r for r in issue.get("refs", []) if isinstance(r, str)]
        rc = issue.get("root_cause")
        if isinstance(rc, dict):
            row["root_cause"] = {k: rc[k] for k in ROOT_CAUSE_FIELDS if isinstance(rc.get(k), str)}
        row["issue_id"] = "issue-%d" % (i + 1)
        issues.append(row)
    return {"issues": issues, "limitations": [x for x in feedback.get("limitations", []) or [] if isinstance(x, str)]}


BUILDER_RECORD_FIELDS = ("task_id", "key", "paper_id", "task_type", "version", "status", "no_score_category", "quality",
                         "dimension_scores", "feedback", "cost", "checks_hard_failed", "checks_flags", "public_evidence",
                         "caveats", "submission_status", "controller_caps")


def builder_record(rec):
    out = {k: rec[k] for k in BUILDER_RECORD_FIELDS if k in rec}
    if "feedback" in out:
        out["feedback"] = whitelist_feedback(out["feedback"])
    if "cost" in out:
        c = out["cost"]
        out["cost"] = {k: c.get(k) for k in ("calls", "by_role", "usage", "calls_without_usage", "wall_seconds")}
    return out


def postprocess(result_path, dest, *, project=True):
    """Gate one scored judge_run_result.json and project its public evidence (child process for memory)."""
    from .public_evidence import project_public_evidence
    result_path, dest = Path(result_path), Path(dest)
    judge = result_path.parent / "judge"
    result = read_json(result_path)
    candidate = read_json(judge / "candidate_judgment.json")
    state = read_json(judge / "tool_state.json")
    failures, translated = gate_same_turn(result, candidate, state)
    records = read_json(judge / "evidence_manifest.json")["records"]
    visibility = {r["evidence_id"]: r.get("visibility") for r in records}
    failures += gate_public_refs(result.get("feedback", {}), state, visibility)
    bundle = None
    if project and not failures:
        bundle = project_public_evidence(records, state, dest / "public_evidence")
        projected = read_json(dest / "public_evidence/receipts.json")
        missing = [r for r in feedback_refs(result["feedback"]) if r not in projected]
        if missing:
            failures.append("feedback refs absent from the public evidence projection: %d" % len(missing))
    del records
    out = {"result_path": str(result_path), "result_sha256": file_hash(result_path), "passed": not failures, "failures": failures,
           "short_refs_translated": len(ref_map(state.get("events", []))),
           "public_evidence": ({"root": bundle["root"], "manifest_hash": bundle["manifest_hash"], "files": len(bundle["files"])}
                               if bundle else None)}
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "gate.json", out)
    return out


def run_postprocess_child(result_path, dest, project=True):
    args = [PY, "-X", "utf8", "-m", "her_bench.evaluation", "postprocess", str(result_path), str(dest)]
    if not project:
        args.append("--no-project")
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf8", env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    if (Path(dest) / "gate.json").is_file():
        return read_json(Path(dest) / "gate.json")
    return {"passed": False, "failures": ["postprocess crashed: " + p.stderr[-600:]], "public_evidence": None}


# ---- evaluation ---------------------------------------------------------------------------------------------------

def default_task_cmd(task_dir, out_root, package, tree, roles, data_root=None):
    cmd = [PY, "-X", "utf8", "-u", "-m", "her_bench.run_task", str(task_dir), str(out_root),
           "--harness-package", str(package), "--harness-tree-sha", tree, "--roles", str(roles)]
    return cmd + (["--data-root", str(data_root)] if data_root else [])


def run_subprocess(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf8")
    row = next((json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
    return row if row is not None else {"status": "no_result", "stderr": (p.stderr or "")[-1500:], "returncode": p.returncode}


class VersionEvaluator:
    """Evaluates one harness version on a task list. Injectable pieces keep tests offline."""

    def __init__(self, *, out_root, package, tree_hash, roles, workers=2, runner=run_subprocess, task_cmd=default_task_cmd,
                 postprocess_fn=run_postprocess_child, version="H?", log=print, data_root=None):
        if not 1 <= workers <= 64:
            raise ProtocolError("workers must be 1..64")
        self.out = Path(out_root)
        self.package, self.tree, self.roles, self.workers = Path(package), tree_hash, Path(roles), workers
        self.runner, self.task_cmd, self.post, self.version, self.log = runner, task_cmd, postprocess_fn, version, log
        self.data_root = data_root
        self.lock = threading.Lock()
        self.halted = threading.Event()

    def result_path(self, key):
        return self.out / (key + ".result.json")

    def _claim(self, key):
        claim = self.out / (key + ".claim")
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return None
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return claim

    def record(self, task, row):
        """Classify a finished task run and gate a scored result; writes <key>.result.json (controller-only)."""
        task_dir = self.out / task["key"]
        jr_path = task_dir / "judge_run_result.json"
        judge = read_json(jr_path) if jr_path.is_file() else None
        calls = run_calls(task_dir) if task_dir.exists() else []
        category, included = classify(row, judge, calls)
        rec = {"task_id": task["task_id"], "key": task["key"], "paper_id": task["paper_id"], "task_type": task["task_type"],
               "version": self.version, "category": category, "row": row, "cost": summarise_calls(calls)}
        if included:
            gate = self.post(jr_path, task_dir / "public_gate")
            rec["gate"] = gate
            if gate.get("passed"):
                rec.update(status="scored", quality=judge["quality"], dimension_scores=judge["dimension_scores"],
                           controller_caps=judge.get("controller_caps"),
                           feedback=judge.get("feedback", {}), public_evidence=gate.get("public_evidence"),
                           checks_hard_failed=row.get("checks_hard_failed"), checks_flags=row.get("checks_flags"),
                           submission_status=row.get("submission_status"),
                           missing_deliverable=missing_deliverable(task_dir, read_json(Path(task["task_dir"]) / "checks.json")["checks"]))
            else:
                rec.update(status="excluded", category="gate_failed", no_score_category="gate_failed")
        else:
            rec.update(status="excluded", no_score_category=category)
        write_json(self.result_path(task["key"]), rec)
        return rec

    def interrupted(self, task):
        """A claim/dir with no result whose process is gone: never rerun. If the task run had finished (judge result on
        disk) the outcome is recovered from its files; otherwise it is a platform interruption."""
        d = self.out / task["key"]
        row = None
        if (d / "judge_run_result.json").is_file():
            checks = read_json(d / "output_checks.json") if (d / "output_checks.json").is_file() else {}
            row = {"status": "recovered_from_files", "judge_status": read_json(d / "judge_run_result.json").get("status"),
                   "submission_status": "harness_failed" if (d / "judge_input_execution").exists() else "completed",
                   "checks_hard_failed": checks.get("hard_failed"), "checks_flags": checks.get("flags_raised")}
        return self.record(task, row)

    def run(self, tasks):
        """One run per task."""
        self.out.mkdir(parents=True, exist_ok=True)
        rate_limited = []
        it = iter(tasks)
        results = {}

        def next_task():
            with self.lock:
                for t in it:
                    if self.result_path(t["key"]).is_file():
                        results[t["key"]] = read_json(self.result_path(t["key"]))
                        continue
                    if (self.out / (t["key"] + ".claim")).exists() or (self.out / t["key"]).exists():
                        # stale claim / leftover dir from a dead earlier process: interruption, no retry
                        results[t["key"]] = self.interrupted(t)
                        continue
                    claim = self._claim(t["key"])
                    if claim is None:
                        continue
                    return t, claim
            return None

        def worker(wid):
            while not self.halted.is_set():
                if rate_limited:
                    self.halted.set()
                    self.log("HALT %s: provider rate limit in %s; no new task started" % (self.version, rate_limited[0]))
                    return
                got = next_task()
                if not got:
                    return
                t, claim = got
                try:
                    self.log("=== %s %s worker %d" % (self.version, t["key"], wid))
                    row = self.runner(self.task_cmd(t["task_dir"], self.out, self.package, self.tree, self.roles, self.data_root))
                    rec = self.record(t, row)
                    with self.lock:
                        results[t["key"]] = rec
                        if rec.get("category") == "platform_rate_limited":
                            rate_limited.append(t["key"])
                    self.log("RESULT %s %s %s %s" % (self.version, t["key"], rec["status"], rec.get("quality", rec.get("no_score_category"))))
                finally:
                    claim.unlink(missing_ok=True)

        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(worker, range(self.workers)))
        pending = [t["key"] for t in tasks if t["key"] not in results]
        return {"results": results, "halted_rate_limit": self.halted.is_set(), "not_started": pending}


def _aggregate_qualities(inc_tasks, quality):
    """The standard aggregation applied to per-task qualities (used for the reporting rule)."""
    from statistics import mean
    grouped = {}
    for t in inc_tasks:
        grouped.setdefault(t["task_type"], {}).setdefault(t["paper_id"], []).append(quality[t["task_id"]])
    paper_scores = {k: {p: mean(v) for p, v in ps.items()} for k, ps in grouped.items()}
    type_scores = {k: mean(ps.values()) for k, ps in paper_scores.items()}
    modules = {k: type_scores[k] for k in ("LIT", "IDEA", "EXP") if k in type_scores}
    if all(k in type_scores for k in ("WRITE_CONTENT", "WRITE_EVIDENCE")):
        modules["WRITE"] = mean(type_scores[k] for k in ("WRITE_CONTENT", "WRITE_EVIDENCE"))
    complete = set(type_scores) == {"LIT", "IDEA", "EXP", "WRITE_CONTENT", "WRITE_EVIDENCE"}
    return {"task_scores": quality, "paper_scores": paper_scores, "task_type_scores": type_scores, "module_scores": modules,
            "total_quality": mean(modules.values()) if complete else None, "scale": [0, 4], "complete_coverage": complete,
            "aggregation": "tasks-within-paper / papers-within-type / WRITE-types / four-modules-equal"}


# ---- aggregation with exclusions ------------------------------------------------------------------------------------

def aggregate_version(tasks, records, *, missing_deliverable_zero=False):
    """Aggregate scored records; excluded tasks (platform failures, judge non-scores) are reported, not counted.

    ``missing_deliverable_zero`` applies the reporting rule: a scored run whose required deliverables are missing or
    placeholders counts as 0 (records carry ``missing_deliverable`` from evaluation). Evolution feedback to the
    builder uses the judge's scores without this rule.
    """
    from .scoring import aggregate
    by_key = {t["key"]: t for t in tasks}
    included = [r for r in records.values() if r.get("status") == "scored"]
    excluded = {k: r.get("no_score_category") or r.get("missing_category") or r.get("status") for k, r in records.items()
                if r.get("status") != "scored"}
    for k in by_key:
        if k not in records:
            excluded[k] = "not_evaluated"
    inc_tasks = [{"task_id": by_key[r["key"]]["task_id"], "task_type": by_key[r["key"]]["task_type"],
                  "paper_id": by_key[r["key"]]["paper_id"]} for r in included]
    zeroed = []
    if missing_deliverable_zero:
        quality = {}
        for r in included:
            q = r["quality"]
            if q and r.get("missing_deliverable"):
                zeroed.append(r["key"])
                q = 0.0
            quality[by_key[r["key"]]["task_id"]] = q
        agg = _aggregate_qualities(inc_tasks, quality) if included else {"total_quality": None}
    else:
        results = [{"task_id": by_key[r["key"]]["task_id"], "task_type": by_key[r["key"]]["task_type"],
                    "paper_id": by_key[r["key"]]["paper_id"], "status": "scored", "dimension_scores": r["dimension_scores"]}
                   for r in included]
        agg = aggregate(inc_tasks, results, require_all_modules=False) if included else {"total_quality": None}
    reasons = {}
    for v in excluded.values():
        reasons[v] = reasons.get(v, 0) + 1
    by_type = {}
    for k, t in by_key.items():
        row = by_type.setdefault(t["task_type"], {"tasks": 0, "scored": 0})
        row["tasks"] += 1
        row["scored"] += k not in excluded
    return {"aggregate": agg, "tasks": len(by_key), "scored": len(included), "excluded": len(excluded),
            "excluded_rate": len(excluded) / len(by_key) if by_key else None, "excluded_reasons": reasons,
            "excluded_tasks": dict(sorted(excluded.items())), "by_type": by_type,
            "missing_deliverable_zero": missing_deliverable_zero, "zeroed_missing_deliverable": sorted(zeroed)}


# ---- scores before the next version -------------------------------------------------------------------------------
# Before a version counts as complete, tasks whose execution was cut by the platform
# (rate limit, interruption, controller error, provider server errors at the end of the run) are run again; tasks whose
# judge produced no score are re-judged on the same evidence (executor not re-run) up to MAX_REJUDGE times. If more
# than MAX_UNSCORED_SHARE of the tasks are still unscored the evaluation stops for inspection; otherwise the remaining
# few are excluded and reported.

EXECUTION_REDO = ("platform_rate_limited", "platform_interrupted", "platform_controller_error")
MAX_REJUDGE = 2
MAX_UNSCORED_SHARE = 0.10


def _free_name(base, stem):
    n = 1
    while (base / ("%s-%d" % (stem, n))).exists() or (base / ("%s-%d.result.json" % (stem, n))).exists():
        n += 1
    return n


def _set_aside_execution(ve, key, why):
    n = _free_name(ve.out, key + "." + why)
    for src, dst in ((ve.out / key, ve.out / ("%s.%s-%d" % (key, why, n))),
                     (ve.result_path(key), ve.out / ("%s.%s-%d.result.json" % (key, why, n))),
                     (ve.out / (key + ".claim"), ve.out / ("%s.%s-%d.claim" % (key, why, n)))):
        if src.exists():
            src.rename(dst)


def _rejudge_once(ve, task, roles_path, log):
    """One same-evidence re-judgment; promoted into the run directory if it scores. -> 'scored'|'unscored'|'rate_limited'."""
    import subprocess
    d = ve.out / task["key"]
    dest = d / "rejudge"
    if dest.exists():
        n = 1
        while (d / ("rejudge.failed-%d" % n)).exists():
            n += 1
        dest.rename(d / ("rejudge.failed-%d" % n))
    args = [PY, "-X", "utf8", "-m", "her_bench.judge", "rejudge", "--task-dir", str(task["task_dir"]),
            "--run-dir", str(d), "--dest", str(dest), "--roles", str(roles_path)]
    if ve.data_root:
        args += ["--data-root", str(ve.data_root)]
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf8", errors="replace")
    jr = dest / "judge_run_result.json"
    res = read_json(jr) if jr.is_file() else {"status": "missing", "message": p.stderr[-400:]}
    msg = (res.get("message") or "") + " " + (res.get("error_type") or "")
    if res.get("status") != "scored" or res.get("quality") is None:
        log("REJUDGE %s %s: %s %s" % (ve.version, task["key"], res.get("status"), msg[:160]))
        if "429" in msg or "rate limit" in msg.lower() or "provider_rate_limit" in msg:
            return "rate_limited"
        return "unscored"
    n = 1
    while (d / ("judge_run_result.unscored-%d.json" % n)).exists():
        n += 1
    if (d / "judge_run_result.json").exists():
        (d / "judge_run_result.json").rename(d / ("judge_run_result.unscored-%d.json" % n))
    if (d / "judge").exists():
        (d / "judge").rename(d / ("judge.unscored-%d" % n))
    if (d / "public_gate").exists():
        (d / "public_gate").rename(d / ("public_gate.unscored-%d" % n))
    (dest / "judge").rename(d / "judge")
    jr.rename(d / "judge_run_result.json")
    dest.rename(d / ("rejudge.promoted-%d" % n))
    rec = ve.interrupted(task)  # re-record from files (same classification and public-evidence gate)
    log("REJUDGE %s %s -> %s %s" % (ve.version, task["key"], rec.get("status"), rec.get("quality")))
    return "scored" if rec.get("status") == "scored" else "unscored"


def _abandoned_on_provider_error(run_dir, tail=3):
    """A provider server or connection error among the last ``tail`` executor calls of the run: the harness most
    likely stopped because of the platform, so the run is repeated once."""
    def _order(p):
        try:
            return (0, int(json.loads(p.read_text(encoding="utf8")).get("call_id")))
        except Exception:
            return (1, p.stat().st_mtime)
    results = sorted(Path(run_dir).glob("executor_calls/*/result.json"), key=_order)
    for r in results[-tail:]:
        try:
            err = json.loads(r.read_text(encoding="utf8")).get("error") or ""
        except Exception:
            continue
        if re.search(r"Model API returned HTTP 5\d\d|Model API connection failed", err):
            return True
    return False


def complete_scores(ve, tasks, roles_path, log=print, max_passes=4):
    """-> {"status": "complete"|"halted_rate_limit"|"unscored", "unscored": {key: category}, "results": {...}}."""
    for _ in range(max_passes):
        recs = {t["key"]: read_json(ve.result_path(t["key"])) for t in tasks if ve.result_path(t["key"]).is_file()}
        missing = [t for t in tasks if t["key"] not in recs]
        redo = [t for t in tasks if t["key"] in recs and recs[t["key"]].get("status") != "scored"
                and recs[t["key"]].get("no_score_category") in EXECUTION_REDO]
        redo += [t for t in tasks if t["key"] in recs and t not in redo and (ve.out / t["key"]).is_dir()
                 and not list(ve.out.glob(t["key"] + ".provider-error-*")) and _abandoned_on_provider_error(ve.out / t["key"])]
        for t in redo:
            why = "provider-error" if _abandoned_on_provider_error(ve.out / t["key"]) else "platform-redo"
            _set_aside_execution(ve, t["key"], why)
            log("REDO execution %s %s (%s)" % (ve.version, t["key"], recs[t["key"]].get("no_score_category")))
        if missing or redo:
            out = ve.run(tasks)
            if out["halted_rate_limit"] or out["not_started"]:
                return {"status": "halted_rate_limit" if out["halted_rate_limit"] else "incomplete", "results": out["results"]}
            continue
        judge_side = [t for t in tasks if recs[t["key"]].get("status") != "scored"]
        if not judge_side:
            return {"status": "complete", "unscored": {}, "results": recs}
        progressed = False
        for t in judge_side:
            tries = len(list((ve.out / t["key"]).glob("rejudge*")))
            if tries >= MAX_REJUDGE:
                continue
            got = _rejudge_once(ve, t, roles_path, log)
            if got == "rate_limited":
                return {"status": "halted_rate_limit", "results": recs}
            progressed = True
        if not progressed:
            break
    recs = {t["key"]: read_json(ve.result_path(t["key"])) for t in tasks if ve.result_path(t["key"]).is_file()}
    left = {k: r.get("no_score_category") for k, r in recs.items() if r.get("status") != "scored"}
    ok = len(recs) == len(tasks) and len(left) <= MAX_UNSCORED_SHARE * len(tasks)
    return {"status": "complete" if ok else "unscored", "unscored": left, "results": recs}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("postprocess")
    p.add_argument("result_path")
    p.add_argument("dest")
    p.add_argument("--no-project", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "postprocess":
        print(json.dumps(postprocess(a.result_path, a.dest, project=not a.no_project)))


if __name__ == "__main__":
    main()
