"""Harness packages: file manifest, identity hash and delivery constraints; small shared helpers."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .io import ProtocolError, digest, file_hash

MAX_PACKAGE_BYTES = 8 * 1024 * 1024
MAX_PACKAGE_FILES = 500
RESERVED_PACKAGE_NAMES = ("worker.py",)
RESERVED_PACKAGE_PREFIXES = ("public/",)


def write_json(path, value):
    """Readable, deterministic, LF-only JSON (atomic replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp-" + os.urandom(6).hex())
    with open(tmp, "w", encoding="utf8", newline="") as f:
        f.write(data)
    os.replace(tmp, path)


def tree_manifest(root):
    """Sorted (path, sha256) rows of every file under root; paths sort case-insensitively per segment on every OS."""
    root = Path(root).resolve(strict=True)
    rows = []
    for p in sorted(root.rglob("*"), key=lambda q: [s.lower() for s in q.relative_to(root).parts]):
        if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()):
            raise ProtocolError("Linked file in package: %s" % p)
        if p.is_file():
            rows.append({"path": p.relative_to(root).as_posix(), "sha256": file_hash(p)})
    return rows


def tree_hash(root):
    """Package identity: digest of the sorted (path, sha256) list."""
    return digest(tree_manifest(root))


def check_package(root):
    """Constraints on a delivered or evaluated harness package. Returns its manifest."""
    root = Path(root)
    rows = tree_manifest(root)
    names = [r["path"] for r in rows]
    if "harness.py" not in names:
        raise ProtocolError("Package lacks harness.py")
    if len(rows) > MAX_PACKAGE_FILES:
        raise ProtocolError("Package has too many files")
    if sum((root / n).stat().st_size for n in names) > MAX_PACKAGE_BYTES:
        raise ProtocolError("Package exceeds byte limit")
    folded = set()
    for n in names:
        if n.casefold() in folded:
            raise ProtocolError("Case-aliased package names")
        folded.add(n.casefold())
        if n in RESERVED_PACKAGE_NAMES or n.startswith(RESERVED_PACKAGE_PREFIXES) or n.startswith(".git/") or n == ".git":
            raise ProtocolError("Reserved package path: " + n)
    return rows


def is_rate_limited(attempt):
    s = json.dumps(attempt)
    return "provider_rate_limit" in s or "HTTP 429" in s


def calls_under(attempts, directory):
    """Journal records whose artifact directory lies under ``directory``."""
    d = Path(os.path.normcase(os.path.abspath(directory)))
    sel = []
    for a in attempts:
        x = a.get("artifact_directory")
        if x:
            p = Path(os.path.normcase(os.path.abspath(x)))
            if p == d or d in p.parents:
                sel.append(a)
    return sel
