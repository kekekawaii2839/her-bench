"""Build the Docker images the benchmark runs in.

  python -m her_bench.images builder                      the builder container (docker/builder/Dockerfile)
  python -m her_bench.images tasks --data DATA [--split search|test] [--keys K1,K2]

Each task image is built from ``<data>/images/<key>/`` (Dockerfile with a digest-pinned base image, requirements.txt
and constraints.txt = the exact package versions of the image used in the paper runs) and tagged
``her-bench/<key>:latest``. Task packages keep the image id published in the paper; the runner maps it to the
locally built tag, so the public task view is unchanged.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from .io import read_json

REPO = Path(__file__).resolve().parents[1]


def tag_for(key):
    return "her-bench/%s:latest" % key.lower()


def _build(context, tag, dockerfile="Dockerfile", build_args=()):
    cmd = ["docker", "build", "--platform", "linux/amd64", "-f", str(Path(context) / dockerfile), "-t", tag]
    for a in build_args:
        cmd += ["--build-arg", a]
    cmd.append(str(context))
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, (p.stderr or p.stdout)[-2000:]


def build_builder():
    code, log = _build(REPO / "docker" / "builder", "her-bench/builder:latest")
    return {"tag": "her-bench/builder:latest", "ok": code == 0, "log": None if code == 0 else log}


def build_task(data_root, key):
    src = Path(data_root) / "images" / key
    with tempfile.TemporaryDirectory(prefix="herbench-image-") as tmp:
        ctx = Path(tmp)
        for f in src.iterdir():
            if f.is_file():
                shutil.copyfile(f, ctx / f.name)
        dockerfile = (ctx / "Dockerfile").read_text(encoding="utf8")
        if (ctx / "constraints.txt").is_file() and "PIP_CONSTRAINT" not in dockerfile:
            # pin every transitive dependency to the versions recorded for the paper's image
            lines = dockerfile.splitlines()
            at = next(i for i, l in enumerate(lines) if l.upper().startswith("FROM ")) + 1
            lines[at:at] = ["COPY constraints.txt /tmp/herbench_constraints.txt", "ENV PIP_CONSTRAINT=/tmp/herbench_constraints.txt"]
            lines.append("ENV PIP_CONSTRAINT=")
            (ctx / "Dockerfile").write_text("\n".join(lines) + "\n", encoding="utf8")
            ignore = ctx / ".dockerignore"
            if ignore.is_file():  # the released .dockerignore files only let Dockerfile and requirements.txt through
                text = ignore.read_text(encoding="utf8")
                ignore.write_text(text.rstrip("\n") + "\n!constraints.txt\n", encoding="utf8")
        code, log = _build(ctx, tag_for(key))
    return {"key": key, "tag": tag_for(key), "ok": code == 0, "log": None if code == 0 else log}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("builder")
    p = sub.add_parser("tasks")
    p.add_argument("--data", required=True)
    p.add_argument("--split", choices=("search", "test"))
    p.add_argument("--keys")
    a = ap.parse_args(argv)
    if a.cmd == "builder":
        print(json.dumps(build_builder(), indent=1))
        return
    keys = a.keys.split(",") if a.keys else [r["key"] for s in ([a.split] if a.split else ["search", "test"])
                                             for r in read_json(Path(a.data) / ("tasks_%s.json" % s))]
    for k in keys:
        print(json.dumps(build_task(a.data, k)), flush=True)


if __name__ == "__main__":
    main()
