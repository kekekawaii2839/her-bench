"""Build and evolve one builder's harness: H0 from scratch, then rounds of search feedback -> edit -> re-evaluation.

  init     --run DIR --agent ID --data DATA [--rounds R]     build H0 (one builder call), commit it as version H0
  advance  --run DIR [--workers N]                          evaluate the newest version on the search split; if more
                                                            rounds remain, let the builder produce the next version
  select   --run DIR [--upto Hk]                            the builder picks its best version from H0..Hk using only
                                                            search information (as available when editing H(k+1))
  test     --run DIR --versions H0,H3 [--workers N]         evaluate frozen versions on the test split
  report   --run DIR                                        per-version scores (reporting rule), costs and the
                                                            Build-Evolve Index of each self-selected version
  status   --run DIR

Run layout (<run>):
  run.json                 agent, rounds, data root, roles, builder profile
  repo/                    the builder's git repository (controller-committed tags H0, H1, ...)
  h0_build/                H0 build call audit and delivered files
  packages/<tag>/          exported version trees (verified against the commit)
  eval/<split>/<tag>/      one directory per task + <key>.result.json + aggregate.json
  edit/<tag>/, select/     builder call audits; staging/ holds the inputs released to the builder
  state.json               versions, operations and evaluations
Every round the builder sees every earlier version's code, its search scores, public feedback and raw public
evidence (Meta-Harness style), and may start from any earlier version. The builder never sees test results.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
import shutil
import time
from pathlib import Path

from . import builders
from .costs import CallLedger
from .evaluation import (VersionEvaluator, aggregate_version, builder_record, complete_scores, run_calls, summarise_calls)
from .io import ProtocolError, file_hash, read_json
from .materials import executor_audience, export_task, load_task
from .packages import check_package, tree_hash, tree_manifest, write_json
from .repo import BuilderRepo

ROOT = Path(__file__).resolve().parent
PROMPTS = ROOT / "prompts"
NOTES = PROMPTS / "evolver_notes.txt"
SCHEMA = PROMPTS / "change_manifest.schema.json"
DEFAULT_ROLES = ROOT / "configs" / "roles.json"
BUILDER_IMAGE_TAG = "her-bench/builder:latest"
DEFAULT_BUILDER_PROFILE = {"resources": {"cpus": 1, "memory_mb": 1024, "disk_mb": 512, "pids_limit": 64, "wall_seconds": 3600},
                           "native_timeout_seconds": 3300, "max_tool_calls": 300, "max_artifact_bytes": 64 * 1024 * 1024,
                           "max_artifact_entries": 2000, "max_input_bytes": 768 * 1024 * 1024}
SMALL_ASSET_BYTES = 256 * 1024
AGG_FIELDS = ("total_quality", "module_scores", "task_type_scores", "paper_scores", "task_scores", "complete_coverage", "scale")



def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def docker_image_id(tag):
    import subprocess
    p = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", tag], capture_output=True, text=True)
    if p.returncode:
        raise ProtocolError("Docker image %s not found; build it first (see README)" % tag)
    return p.stdout.strip()


# ----------------------------------------------------------------------------- tasks
def load_tasks(data_root, split):
    """Tasks of one split: [{key, paper_id, task_type, task_id, task_dir}] in release order."""
    data_root = Path(data_root).resolve(strict=True)
    rows = read_json(data_root / ("tasks_%s.json" % split))
    out = []
    for r in rows:
        d = data_root / "tasks" / split / r["key"]
        if file_hash(d / "package" / "task.json") != r["task_json_sha256"] or file_hash(d / "checks.json") != r["checks_json_sha256"]:
            raise ProtocolError("Task files changed: " + r["key"])
        out.append({"key": r["key"], "paper_id": r["paper_id"], "task_type": r["task_type"], "task_id": r["task_id"],
                    "task_dir": str(d)})
    return out


def export_search_release(tasks, dest):
    """Public task views (task.json + public assets <= 256 KiB each) of every search task; built once per run."""
    dest = Path(dest)
    if dest.exists():
        return read_json(dest / "index.json")
    tmp = dest.with_name(dest.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    index = []
    for t in tasks:
        package = Path(t["task_dir"]) / "package"
        task = load_task(package / "task.json")
        full = tmp / "_full" / t["key"]
        export_task(task, package, full, audience=executor_audience(task))
        out = tmp / t["key"]
        out.mkdir(parents=True)
        shutil.copyfile(full / "task.json", out / "task.json")
        omitted = []
        for row in tree_manifest(full):
            if row["path"] == "task.json":
                continue
            src = full / row["path"]
            if src.stat().st_size <= SMALL_ASSET_BYTES:
                (out / row["path"]).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, out / row["path"])
            else:
                omitted.append({"path": row["path"], "sha256": row["sha256"], "bytes": src.stat().st_size})
        index.append({"key": t["key"], "task_id": t["task_id"], "paper_id": t["paper_id"], "task_type": t["task_type"],
                      "path": t["key"], "omitted_large_assets": omitted})
    shutil.rmtree(tmp / "_full")
    write_json(tmp / "index.json", {"tasks": index, "scope": "Public executor task views; large public assets listed by hash, not copied."})
    tmp.rename(dest)
    return read_json(dest / "index.json")


# ----------------------------------------------------------------------------- run state
class Run:
    def __init__(self, root):
        self.root = Path(root)
        self.cfg = read_json(self.root / "run.json")
        self.repo = BuilderRepo(self.root)

    @property
    def data(self):
        return Path(self.cfg["data_root"])

    def tasks(self, split):
        return load_tasks(self.data, split)

    def state(self):
        return read_json(self.root / "state.json")

    def save(self, state):
        write_json(self.root / "state.json", state)

    def records(self, split, version):
        d = self.root / "eval" / split / version
        return {p.name[:-len(".result.json")]: read_json(p) for p in sorted(d.glob("*.result.json"))
                if "." not in p.name[:-len(".result.json")]} if d.is_dir() else {}

    def package(self, version):
        state = self.state()
        vrec = next(v for v in state["versions"] if v["version"] == version)
        pkg = self.root / "packages" / version
        if not pkg.exists():
            self.repo.export(version, pkg)
        if tree_hash(pkg) != vrec["tree_hash"]:
            raise ProtocolError("Exported package differs from the committed version")
        return pkg, vrec["tree_hash"]


class _Lock:
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise ProtocolError("Another process holds %s (if none is running, remove it)" % self.path)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)

    def __exit__(self, *a):
        self.path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- init / H0
def init(run_root, *, agent, data_root, rounds, roles=DEFAULT_ROLES, profile=None, h0_package=None):
    """Build H0 with the agent (or import a given H0 package) and commit it as the first version."""
    run_root = Path(run_root)
    if (run_root / "run.json").exists():
        raise ProtocolError("Run already initialized: " + str(run_root))
    if type(rounds) is not int or not 0 <= rounds <= 50:
        raise ProtocolError("rounds must be an integer 0..50")
    builders.agent_config(agent)
    load_tasks(data_root, "search")
    run_root.mkdir(parents=True, exist_ok=True)
    prof = dict(profile or DEFAULT_BUILDER_PROFILE)
    write_json(run_root / "run.json", {"agent": agent, "rounds": rounds, "data_root": str(Path(data_root).resolve()),
                                       "roles": read_json(Path(roles)), "builder_profile": prof, "created_at": _now()})
    if h0_package is None:
        result, error = builders.build_h0(agent, run_root / "h0_build")
        h0_package = run_root / "h0_build" / "artifacts"
        if error or not (h0_package / "harness.py").is_file():
            raise ProtocolError("H0 build delivered no harness.py: %s" % error)
    check_package(h0_package)
    info = BuilderRepo(run_root).init(h0_package, builder_id=agent, builder_model=builders.agent_config(agent)["model"],
                                      builder_agent=agent)
    write_json(run_root / "state.json", {"versions": [{**{k: v for k, v in info.items() if k != "files"}, "round": 0}],
                                         "ops": {}, "evaluations": {}, "selections": {}})
    return {"status": "initialized", "h0": info["commit"], "tree_hash": info["tree_hash"]}


# ----------------------------------------------------------------------------- evaluation
def evaluate(run, version, split, *, workers=4, log=print):
    state = run.state()
    key = "%s/%s" % (split, version)
    if state["evaluations"].get(key, {}).get("status") == "complete":
        return state["evaluations"][key]
    tasks = run.tasks(split)
    pkg, tree = run.package(version)
    roles_file = run.root / "roles.json"
    write_json(roles_file, run.cfg["roles"])
    ve = VersionEvaluator(out_root=run.root / "eval" / split / version, package=pkg, tree_hash=tree, roles=roles_file,
                          workers=workers, version=version, log=log, data_root=run.data)
    state["evaluations"][key] = {"status": "running", "at": _now()}
    run.save(state)
    out = ve.run(tasks)
    if out["halted_rate_limit"] or out["not_started"]:
        state["evaluations"][key] = {"status": "halted_rate_limit" if out["halted_rate_limit"] else "incomplete",
                                     "not_started": len(out["not_started"]), "at": _now()}
        run.save(state)
        return state["evaluations"][key]
    cs = complete_scores(ve, tasks, roles_file, log=log)
    if cs["status"] != "complete":
        state["evaluations"][key] = {"status": cs["status"], "unscored": cs.get("unscored"), "at": _now()}
        run.save(state)
        return state["evaluations"][key]
    agg = aggregate_version(tasks, cs["results"])
    write_json(run.root / "eval" / split / version / "aggregate.json", agg)
    state["evaluations"][key] = {"status": "complete", "at": _now(), "total_quality": agg["aggregate"].get("total_quality"),
                                 "scored": agg["scored"], "excluded": agg["excluded"]}
    run.save(state)
    return state["evaluations"][key]


# ----------------------------------------------------------------------------- builder view
def version_summary_for_builder(version):
    agg = version.get("aggregate", {}) or {}
    return {"version_id": version["version"], "commit": version.get("commit"), "tree_hash": version.get("tree_hash"),
            "search": {k: (agg.get("aggregate") or {}).get(k) for k in AGG_FIELDS} | {
                "tasks": agg.get("tasks"), "scored": agg.get("scored"), "excluded": agg.get("excluded"),
                "excluded_rate": agg.get("excluded_rate"), "excluded_reasons": agg.get("excluded_reasons"),
                "excluded_tasks": {k: "no score: " + str(v) for k, v in (agg.get("excluded_tasks") or {}).items()}},
            "cost": version.get("cost")}


def make_builder_view(*, round_number, builder_id, versions, records_by_version, search_index, evidence_paths):
    recs = {}
    for v, rows in records_by_version.items():
        out = {}
        for key, r in rows.items():
            b = builder_record(r)
            if b.get("status") != "scored":
                b["status"] = "no score: " + str(r.get("no_score_category") or r.get("missing_category") or r.get("status"))
            if key in evidence_paths.get(v, {}):
                b["public_evidence"] = evidence_paths[v][key]
            else:
                b.pop("public_evidence", None)
            out[key] = b
        recs[v] = out
    return {"schema_version": "evolution-v2-builder-view-1", "phase": "search", "mode": "search_only", "round": round_number,
            "builder_id": builder_id, "versions": [version_summary_for_builder(v) for v in versions],
            "search_tasks": search_index["tasks"], "records": recs,
            "paths": {"previous": "/inputs/previous", "history": "/inputs/history", "search": "/inputs/search",
                      "search_evidence": "/inputs/search_evidence", "change_manifest_schema": "/inputs/change_manifest.schema.json",
                      "notes": "/inputs/EVOLVER_V2_NOTES.txt"},
            "not_included": ["private references", "hidden test tasks/results", "internal judge rationale", "controller logs"]}


def split_view(view):
    """Small derived files with the same content as builder_view.json: per-version summary, per-task score tables,
    one record per task."""
    table = {}
    for v, rows in view.get("records", {}).items():
        table[v] = {"version_id": v, "tasks": {k: {"task_type": r.get("task_type"), "status": r.get("status"), "quality": r.get("quality"),
                                                   "dimension_scores": r.get("dimension_scores"),
                                                   "controller_caps": (r.get("controller_caps") or {}).get("changed")}
                                               for k, r in rows.items()}}
    summary = {"schema_version": "evolution-v2-version-summary-1", "round": view.get("round"), "versions": view.get("versions"),
               "per_task_scores": "/inputs/scores/<version>.json (one compact table per version)",
               "detail": "per-task records with public feedback: /inputs/records/<version>/<task key>.json; full view: /inputs/builder_view.json"}
    return summary, table, {(v, k): r for v, rows in view.get("records", {}).items() for k, r in rows.items()}


def check_view_is_public(view):
    """Static guard: no internal judge fields anywhere in the builder view."""
    banned = {"judgment", "serious_issues", "uncertainty", "rationale", "private", "row", "result_path", "gate"}

    def walk(x, path=""):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in banned:
                    raise ProtocolError("Builder view contains a non-public field: %s%s" % (path, k))
                walk(v, path + k + ".")
        elif isinstance(x, list):
            for v in x:
                walk(v, path)
    walk(view)
    return True


def _model_requests(run_dir, dest):
    """The exact requests the harness sent to the executor model, in call order (gzip JSONL {"n", "request"}).
    The executor only ever sees public task material, so these contain nothing private."""
    run_dir = Path(run_dir)

    def order(p):
        try:
            return (0, int(read_json(p.parent / "result.json").get("call_id")))
        except Exception:
            return (1, p.stat().st_mtime)
    calls = sorted(run_dir.glob("executor_calls/*/http_request_body.json"), key=order) if run_dir.is_dir() else []
    if not calls:
        return 0
    out = dest / "model_requests.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf8") as f:
        for i, c in enumerate(calls, 1):
            try:
                body = json.loads(c.read_text(encoding="utf8"))
            except Exception:
                continue
            f.write(json.dumps({"n": i, "request": body}, ensure_ascii=False) + "\n")
    return out.stat().st_size


def _evidence_for_view(run, version, records, dest, cap, prefix):
    paths, used, omitted = {}, 0, []
    for key, r in sorted(records.items()):
        pe = (r.get("gate") or {}).get("public_evidence")
        if r.get("status") != "scored" or not pe:
            continue
        src = Path(pe["root"])
        size = sum(p.stat().st_size for p in src.rglob("*") if p.is_file())
        if used + size > cap:
            omitted.append(key)
            continue
        shutil.copytree(src, Path(dest) / key)
        used += size + _model_requests(run.root / "eval" / "search" / version / key, Path(dest) / key)
        paths[key] = prefix + key
    return {version: paths}, used, omitted


def version_cost(run, version):
    edit = summarise_calls(run_calls(run.root / "edit" / version)) if version != "H0" else \
        summarise_calls(run_calls(run.root / "h0_build"))
    return {"build" if version == "H0" else "edit": edit,
            "eval_search": summarise_calls(run_calls(run.root / "eval" / "search" / version))}


def builder_view(run, upto, staging, cap):
    tasks = run.tasks("search")
    search_index = export_search_release(tasks, run.root / "search_release")
    state = run.state()
    versions, recs = [], {}
    for v in state["versions"]:
        if int(v["version"][1:]) > int(upto[1:]):
            continue
        recs[v["version"]] = run.records("search", v["version"])
        agg = read_json(run.root / "eval" / "search" / v["version"] / "aggregate.json")
        versions.append({**v, "aggregate": agg, "cost": version_cost(run, v["version"])})
    ev_dir = Path(staging) / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    paths, used, omitted = {}, 0, {}
    for vname in sorted(recs, key=lambda v: int(v[1:]), reverse=True):  # newest first: only older versions can be cut
        p, u, o = _evidence_for_view(run, vname, recs[vname], ev_dir / vname, cap - used, "/inputs/search_evidence/%s/" % vname)
        paths.update(p)
        used += u
        omitted[vname] = o
    view = make_builder_view(round_number=int(upto[1:]) + 1, builder_id=run.cfg["agent"], versions=versions,
                             records_by_version=recs, search_index=search_index, evidence_paths=paths)
    view["public_evidence_release"] = {"versions": sorted(recs, key=lambda v: int(v[1:])), "bytes": used,
                                       "omitted_for_size": omitted, "layout": "/inputs/search_evidence/<version>/<task key>/"}
    check_view_is_public(view)
    return view, ev_dir


def stage_inputs(*, staging, previous_dir, history_dir, search_dir, evidence_dir, view):
    """{container path under /inputs: host file}."""
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    write_json(staging / "builder_view.json", view)
    inputs = {"builder_view.json": staging / "builder_view.json", "change_manifest.schema.json": SCHEMA,
              "EVOLVER_V2_NOTES.txt": NOTES, "PLATFORM_FACTS.txt": builders.PLATFORM_FACTS}
    summary, tables, records = split_view(view)
    write_json(staging / "version_summary.json", summary)
    inputs["version_summary.json"] = staging / "version_summary.json"
    for v, tab in tables.items():
        write_json(staging / "scores" / (v + ".json"), tab)
        inputs["scores/%s.json" % v] = staging / "scores" / (v + ".json")
    for (v, k), r in records.items():
        write_json(staging / "records" / v / (k + ".json"), r)
        inputs["records/%s/%s.json" % (v, k)] = staging / "records" / v / (k + ".json")
    for label, root in (("previous", previous_dir), ("history", history_dir), ("search", search_dir), ("search_evidence", evidence_dir)):
        if root is None or not Path(root).is_dir():
            continue
        for row in tree_manifest(root):
            inputs[label + "/" + row["path"]] = Path(root) / row["path"]
    return inputs


def call_builder(builder, request, inputs, *, selection=False):
    """Run one builder operation with the controller-staged inputs."""
    return builder.select(request=request, inputs=inputs) if selection else builder.evolve(request=request, inputs=inputs)


def _builder(run, audit_root):
    prof = copy.deepcopy(run.cfg["builder_profile"])
    prof["image_id"] = docker_image_id(BUILDER_IMAGE_TAG)
    return builders.make_builder(run.cfg["agent"], ledger=CallLedger(Path(audit_root) / "calls"), audit_root=audit_root,
                                 profile=prof)


def edit(run, tag, prev):
    staging = run.root / "staging" / tag
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    run.repo.export(prev, staging / "previous")
    run.repo.readonly_release(staging / "history")
    view, ev_dir = builder_view(run, prev, staging, run.cfg["builder_profile"]["max_input_bytes"] // 2)
    inputs = stage_inputs(staging=staging / "release", previous_dir=staging / "previous", history_dir=staging / "history",
                          search_dir=run.root / "search_release", evidence_dir=ev_dir, view=view)
    request = {"operation": "evolve-" + prev, "workspace": str(staging.resolve()),
               "current_harness": str((staging / "previous").resolve()), "search_directory": str((run.root / "search_release").resolve()),
               "builder_view": view, "output_directory": str((staging / "output").resolve())}
    call_builder(_builder(run, run.root / "edit" / tag), request, inputs)
    delivered = staging / "output" / "candidate"
    if not delivered.is_dir():
        raise ProtocolError("Builder delivered no /work/candidate")
    return delivered


def validate_change_manifest(value, valid_task_ids=None):
    """Validate against the fixed JSON Schema; evidence entries must be known task ids or feedback refs."""
    import re
    import jsonschema
    try:
        jsonschema.Draft202012Validator(read_json(SCHEMA)).validate(value)
    except jsonschema.ValidationError as exc:
        raise ProtocolError("change_manifest.json invalid: %s at %s" % (exc.message, "/".join(map(str, exc.absolute_path))))
    if valid_task_ids is not None:
        for change in value["changes"]:
            for ev in change["evidence"]:
                if not (ev in valid_task_ids or re.fullmatch(r"(task-[0-9a-f]{32}|feedback:task-[0-9a-f]{32}#issue-\d+|[0-9a-f]{64})", ev)):
                    raise ProtocolError("change_manifest evidence is neither a task id nor a feedback ref: " + ev)
                if ev.startswith("task-") and ev not in valid_task_ids:
                    raise ProtocolError("change_manifest cites an unknown task id: " + ev)
    return value


# ----------------------------------------------------------------------------- commands
def advance(run_root, *, workers=4, log=print):
    run = Run(run_root)
    with _Lock(run.root / "advance.lock"):
        state = run.state()
        for r in range(0, run.cfg["rounds"] + 1):
            tag = "H%d" % r
            if r > 0 and tag not in [v["version"] for v in run.state()["versions"]]:
                op = "edit-" + tag
                state = run.state()
                if state["ops"].get(op, {}).get("status") in ("started", "failed"):
                    return {"status": "blocked_unresolved_builder_operation", "operation": op, "detail": state["ops"][op],
                            "note": "a builder call is never retried automatically; inspect edit/%s and staging/%s" % (tag, tag)}
                state["ops"][op] = {"status": "started", "at": _now()}
                run.save(state)
                try:
                    delivered = edit(run, tag, "H%d" % (r - 1))
                    check_package(delivered)
                    manifest = validate_change_manifest(read_json(delivered / "change_manifest.json"),
                                                        {t["task_id"] for t in run.tasks("search")})
                    info = run.repo.commit_version(delivered, tag, message="%s: round %d" % (tag, r))
                except Exception as exc:
                    state["ops"][op] = {"status": "failed", "at": _now(), "error": "%s: %s" % (type(exc).__name__, str(exc)[:800])}
                    run.save(state)
                    return {"status": "builder_round_failed", "operation": op, "error": state["ops"][op]["error"]}
                state["versions"].append({**{k: v for k, v in info.items() if k != "files"}, "round": r,
                                          "change_manifest_changes": len(manifest["changes"])})
                state["ops"][op] = {"status": "complete", "at": _now()}
                run.save(state)
            ev = evaluate(run, tag, "search", workers=workers, log=log)
            if ev.get("status") != "complete":
                return {"status": ev.get("status"), "version": tag, "detail": ev,
                        "resume": "rerun advance; finished tasks are kept"}
    return {"status": "rounds_complete", "versions": [v["version"] for v in run.state()["versions"]]}


def select(run_root, upto=None):
    """Builder chooses its best version among H0..upto with the information it had when editing the next version."""
    run = Run(run_root)
    state = run.state()
    upto = upto or state["versions"][-1]["version"]
    if state["selections"].get(upto):
        return state["selections"][upto]
    staging = run.root / "staging" / ("select-" + upto)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    run.repo.readonly_release(staging / "history")
    view, ev_dir = builder_view(run, upto, staging, run.cfg["builder_profile"]["max_input_bytes"] // 2)
    inputs = stage_inputs(staging=staging / "release", previous_dir=None, history_dir=staging / "history",
                          search_dir=run.root / "search_release", evidence_dir=ev_dir, view=view)
    request = {"operation": "select", "workspace": str(staging.resolve()),
               "search_directory": str((run.root / "search_release").resolve()), "builder_view": view,
               "output_directory": str((staging / "output").resolve())}
    choice = call_builder(_builder(run, run.root / "select" / upto), request, inputs, selection=True)
    names = [v["version"] for v in state["versions"] if int(v["version"][1:]) <= int(upto[1:])]
    if choice.get("version_id") not in names:
        raise ProtocolError("Selection names no available version")
    state = run.state()
    state["selections"][upto] = choice
    run.save(state)
    return choice


def test(run_root, versions, *, workers=4, log=print):
    run = Run(run_root)
    return {v: evaluate(run, v, "test", workers=workers, log=log) for v in versions}


def build_evolve_index(s0, s, max_score=4.0):
    """Build-Evolve Index (0-100): half the share of the maximum score H0 reaches, half the share of the remaining
    headroom that evolution closes (negative if the self-selected version scores below H0). Rounded to an integer."""
    evolve = 1.0 if s0 >= max_score else (s - s0) / (max_score - s0)
    return round(100 * 0.5 * (s0 / max_score + evolve))


def report(run_root):
    """Per-version scores under the reporting rule (missing or placeholder deliverables count as 0), costs, and the
    Build-Evolve Index of each self-selected version on the held-out (test) split."""
    run = Run(run_root)
    out = {"agent": run.cfg["agent"], "versions": [], "selections": run.state()["selections"]}
    for v in run.state()["versions"]:
        row = {"version": v["version"], "round": v["round"], "commit": v.get("commit")}
        for split in ("search", "test"):
            recs = run.records(split, v["version"])
            if recs:
                agg = aggregate_version(run.tasks(split), recs, missing_deliverable_zero=True)
                row[split] = {"total_quality": agg["aggregate"].get("total_quality"),
                              "module_scores": agg["aggregate"].get("module_scores"),
                              "scored": agg["scored"], "excluded": agg["excluded"],
                              "zeroed_missing_deliverable": len(agg["zeroed_missing_deliverable"]),
                              "cost": summarise_calls(run_calls(run.root / "eval" / split / v["version"]))}
        row["builder_cost"] = summarise_calls(run_calls(run.root / ("h0_build" if v["version"] == "H0" else "edit/" + v["version"])))
        out["versions"].append(row)
    held_out = {r["version"]: (r.get("test") or {}).get("total_quality") for r in out["versions"]}
    out["build_evolve_index"] = {}
    for upto, choice in out["selections"].items():
        s0, s = held_out.get("H0"), held_out.get(choice.get("version_id"))
        if s0 is not None and s is not None:
            out["build_evolve_index"][upto] = {"self_selected": choice.get("version_id"),
                                               "held_out_H0": s0, "held_out_self_selected": s,
                                               "bei": build_evolve_index(s0, s)}
    write_json(run.root / "report.json", out)
    return out


def status(run_root):
    run = Run(run_root)
    s = run.state()
    return {"agent": run.cfg["agent"], "rounds": run.cfg["rounds"], "versions": [v["version"] for v in s["versions"]],
            "ops": s["ops"], "evaluations": s["evaluations"], "selections": s["selections"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--run", required=True)
    p.add_argument("--agent", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--roles", default=str(DEFAULT_ROLES))
    p.add_argument("--h0-package", help="use an existing H0 package instead of building one")
    p = sub.add_parser("advance")
    p.add_argument("--run", required=True)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("select")
    p.add_argument("--run", required=True)
    p.add_argument("--upto")
    p = sub.add_parser("test")
    p.add_argument("--run", required=True)
    p.add_argument("--versions", required=True)
    p.add_argument("--workers", type=int, default=4)
    for name in ("report", "status"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "init":
        res = init(a.run, agent=a.agent, data_root=a.data, rounds=a.rounds, roles=a.roles, h0_package=a.h0_package)
    elif a.cmd == "advance":
        res = advance(a.run, workers=a.workers)
    elif a.cmd == "select":
        res = select(a.run, a.upto)
    elif a.cmd == "test":
        res = test(a.run, a.versions.split(","), workers=a.workers)
    elif a.cmd == "report":
        res = report(a.run)
    else:
        res = status(a.run)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
