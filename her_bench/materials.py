"""Material checks and explicit public-view exports. Not an execution sandbox."""
from __future__ import annotations

from pathlib import Path
import shutil

from .io import ProtocolError, contained, digest, file_hash, read_json, relative_path, write_json
from .scoring import TASK_TYPES

TASK_GATES = ("source_semantics", "rights", "input_leakage", "runtime", "judge_behavior")
PUBLIC_FIELDS = {"task_id", "task_type", "prompt", "inputs", "output_contract", "resources", "tools", "public_rubric"}


def check_task(task: dict, root: Path) -> list[str]:
    required = {"schema_version", "task_id", "task_type", "paper_id", "split", "public", "private", "assets"}
    if not required.issubset(task) or task["schema_version"] != "0.1":
        raise ProtocolError("Incomplete task manifest")
    for key in ("task_id", "paper_id"):
        if not isinstance(task[key], str) or not task[key]:
            raise ProtocolError("Task and source-paper IDs must be nonempty")
    # Released task packages carry the benchmark split ("search" = development set, "test" = held-out set);
    # "development" is accepted for packages from task construction.
    if task["task_type"] not in TASK_TYPES or task["split"] not in ("development", "search", "test"):
        raise ProtocolError("Unknown task type/split")
    public = task["public"]
    if set(public) != PUBLIC_FIELDS or public["task_id"] != task["task_id"] or public["task_type"] != task["task_type"]:
        raise ProtocolError("Public task view violates explicit field contract")
    if not isinstance(public["prompt"], str) or not public["prompt"].strip():
        raise ProtocolError("Task requires a substantive prompt")
    names, ids = set(), set()
    for asset in task["assets"]:
        relative_path(asset["path"])
        if asset["path"].casefold() in names or asset["asset_id"] in ids:
            raise ProtocolError("Duplicate asset identity/path (case-insensitive)")
        names.add(asset["path"].casefold())
        ids.add(asset["asset_id"])
        if asset["visibility"] not in ("public", "private"):
            raise ProtocolError("Unknown asset visibility")
        p = contained(root, asset["path"], must_exist=True)
        if not p.is_file() or file_hash(p) != asset["sha256"]:
            raise ProtocolError("Missing or mutated asset")
    public_ids = {a["asset_id"] for a in task["assets"] if a["visibility"] == "public"}
    if not isinstance(public["inputs"], list) or set(public["inputs"]) != public_ids:
        raise ProtocolError("Public inputs must exactly enumerate public assets")
    # Optional construction-time gate records; released task packages do not carry them.
    gates = task.get("gates")
    if gates is None:
        return []
    if set(gates) != set(TASK_GATES):
        raise ProtocolError("Gate records must cover every material/runtime/judge gate")
    incomplete = [k for k in TASK_GATES if gates[k].get("status") != "passed"]
    for name, gate in gates.items():
        if gate.get("status") not in ("passed", "pending", "blocked", "not_applicable") or not gate.get("evidence"):
            raise ProtocolError(f"Gate {name} needs status and evidence/reason")
    return incomplete


EXECUTOR_AUDIENCE = {"development": "development_executor", "search": "search_executor", "test": "hidden_executor"}


def executor_audience(task: dict) -> str:
    """The executor role allowed to receive this task's public view (one per split)."""
    if task.get("split") not in EXECUTOR_AUDIENCE:
        raise ProtocolError("Unknown task split")
    return EXECUTOR_AUDIENCE[task["split"]]


def export_task(task: dict, asset_root: Path, destination: Path, *, audience: str) -> dict:
    pending = check_task(task, asset_root)
    if audience not in ("development_executor", "search_executor", "hidden_executor"):
        raise ProtocolError("Export audience must be an executor role")
    expected = {"development_executor": "development", "search_executor": "search", "hidden_executor": "test"}
    if task["split"] != expected[audience]:
        raise ProtocolError("Audience cannot access this split")
    if destination.exists():
        raise ProtocolError("Export needs a new directory; no residual private files allowed")
    # Validate everything before writing any publication bytes.
    sources = [(a, contained(asset_root, a["path"], must_exist=True)) for a in task["assets"] if a["visibility"] == "public"]
    destination.mkdir(parents=True)
    releases = []
    for asset, source in sources:
        target = contained(destination, (asset["path"] if asset["path"].startswith("assets/") else "assets/" + asset["path"]))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if file_hash(target) != asset["sha256"]:
            raise ProtocolError("Asset changed during export")
        releases.append({"asset_id": asset["asset_id"], "path": (asset["path"] if asset["path"].startswith("assets/") else "assets/" + asset["path"]), "sha256": asset["sha256"]})
    view = dict(task["public"])
    view["asset_manifest"] = releases
    view["release_mode"] = "development_not_formal_acceptance"  # recorded verbatim in every released task view
    write_json(destination / "task.json", view, exclusive=True)
    return {"task_id": task["task_id"], "public_view_hash": digest(view), "pending_gates": pending,
            "private_assets_exported": 0, "os_isolation_verified": False}


def load_task(path: Path) -> dict:
    task = read_json(path)
    check_task(task, path.parent)
    return task
