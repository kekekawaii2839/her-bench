"""One independent git repository per builder.

A builder = builder model + builder harness/agent; either change means a different builder and a different repo.
Layout: <run_root>/repo (controller-only working repository).
  * H0 is the initial commit (tag H0) in every builder repo.
  * Each round the CONTROLLER copies the delivered /work/candidate into the repo, commits and tags H<r>; the commit
    tree is verified byte-for-byte against the delivered files.
  * The builder only ever receives a read-only release: a git bundle plus every version expanded and the diffs
    (it can clone the bundle into a scratch copy; it never gets commit rights or a push target).
System git CLI via subprocess; identity and byte-exactness settings are repo-local; global config is never touched.
"""
from pathlib import Path
import os
import shutil
import subprocess

from .io import ProtocolError, file_hash
from .packages import check_package, tree_manifest, tree_hash, write_json

CONTROLLER_NAME = "mrhbench-evolution-controller"  # author/committer of controller commits
CONTROLLER_EMAIL = "controller@mrhbench.invalid"


def _env():
    env = dict(os.environ)
    # isolate from user/system git configuration (global config is not read, never written)
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0",
               GIT_AUTHOR_NAME=CONTROLLER_NAME, GIT_AUTHOR_EMAIL=CONTROLLER_EMAIL,
               GIT_COMMITTER_NAME=CONTROLLER_NAME, GIT_COMMITTER_EMAIL=CONTROLLER_EMAIL)
    return env


def git(repo, *args, input_bytes=None, check=True):
    p = subprocess.run(["git", "-C", str(repo), *args], input=input_bytes, capture_output=True, env=_env())
    if check and p.returncode:
        raise ProtocolError("git %s failed: %s" % (" ".join(args), p.stderr.decode("utf8", "replace")[-800:]))
    return p.stdout


def _clear_worktree(repo):
    for child in Path(repo).iterdir():
        if child.name == ".git":
            continue
        shutil.rmtree(child) if child.is_dir() else child.unlink()


def _copy_tree(src, repo):
    for row in tree_manifest(src):
        dest = Path(repo) / row["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(src) / row["path"], dest)


def committed_files(repo, ref):
    """{path: bytes} of the commit tree at ref (exact blob bytes)."""
    listing = git(repo, "ls-tree", "-r", "-z", "--full-tree", ref).split(b"\0")
    out = {}
    for entry in listing:
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        mode, kind, sha = meta.split(b" ")
        if kind != b"blob":
            raise ProtocolError("Unexpected tree entry kind")
        out[path.decode("utf8")] = git(repo, "cat-file", "blob", sha.decode())
    return out


def verify_commit_equals(repo, ref, delivered):
    files = committed_files(repo, ref)
    rows = tree_manifest(delivered)
    if sorted(files) != sorted(r["path"] for r in rows):
        raise ProtocolError("Committed file set differs from delivered files")
    for r in rows:
        if files[r["path"]] != (Path(delivered) / r["path"]).read_bytes():
            raise ProtocolError("Committed bytes differ from delivered bytes: " + r["path"])
    return True


class BuilderRepo:
    def __init__(self, builder_root):
        self.builder_root = Path(builder_root)
        self.path = self.builder_root / "repo"

    # -- creation ---------------------------------------------------------------------------------------------
    def init(self, h0_package, *, builder_id, builder_model, builder_agent):
        if self.path.exists():
            raise ProtocolError("Builder repo already exists: " + str(self.path))
        check_package(h0_package)
        self.path.mkdir(parents=True)
        git(self.path, "init", "-q", "-b", "main")
        for k, v in (("user.name", CONTROLLER_NAME), ("user.email", CONTROLLER_EMAIL), ("core.autocrlf", "false"),
                     ("core.safecrlf", "false"), ("commit.gpgsign", "false"), ("tag.gpgsign", "false"),
                     ("core.hooksPath", os.devnull), ("core.fileMode", "false")):
            git(self.path, "config", "--local", k, v)
        info = self.path / ".git/info"
        info.mkdir(parents=True, exist_ok=True)
        with open(info / "attributes", "w", encoding="utf8", newline="") as f:
            f.write("* -text\n")  # byte-exact: no line-ending or filter conversion
        return self.commit_version(h0_package, "H0", message="H0: frozen initial harness (builder %s, model %s, agent %s)"
                                   % (builder_id, builder_model, builder_agent))

    def commit_version(self, delivered, tag, *, message):
        delivered = Path(delivered)
        check_package(delivered)
        if git(self.path, "tag", "--list", tag).strip():
            raise ProtocolError("Version tag already exists: " + tag)
        _clear_worktree(self.path)
        _copy_tree(delivered, self.path)
        git(self.path, "add", "-A", "--", ".")
        git(self.path, "commit", "-q", "--allow-empty", "--no-verify", "-m", message)
        git(self.path, "tag", "-a", tag, "-m", message)
        verify_commit_equals(self.path, tag, delivered)
        commit = git(self.path, "rev-parse", tag + "^{commit}").decode().strip()
        tree = git(self.path, "rev-parse", tag + "^{tree}").decode().strip()
        return {"version": tag, "commit": commit, "git_tree": tree, "tree_hash": tree_hash(delivered),
                "files": tree_manifest(delivered)}

    def tags(self):
        names = git(self.path, "tag", "--list", "H*").decode().split()
        return sorted(names, key=lambda x: int(x[1:]))

    def export(self, tag, dest):
        """Materialize a version tree for evaluation; verified against the commit bytes."""
        dest = Path(dest)
        if dest.exists():
            raise ProtocolError("Export destination exists")
        files = committed_files(self.path, tag)
        for name, data in files.items():
            p = dest / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        verify_commit_equals(self.path, tag, dest)
        return tree_hash(dest)

    # -- builder release (read-only) ---------------------------------------------------------------------------
    def readonly_release(self, dest):
        """git bundle + expanded versions + log + consecutive diffs. Copies only; the controller repo is not exposed."""
        dest = Path(dest)
        if dest.exists():
            raise ProtocolError("Release destination exists")
        dest.mkdir(parents=True)
        git(self.path, "bundle", "create", str((dest / "history.bundle").resolve()), "--all")
        tags = self.tags()
        for t in tags:
            for name, data in committed_files(self.path, t).items():
                p = dest / "versions" / t / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
        log = git(self.path, "log", "--stat", "--decorate", "--date=iso-strict", "main")
        (dest / "log.txt").write_bytes(log)
        for a, b in zip(tags, tags[1:]):
            p = dest / "diffs" / ("%s..%s.diff" % (a, b))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(git(self.path, "diff", "--no-color", "--binary", a, b))
        with open(dest / "README.txt", "w", encoding="utf8", newline="") as f:
            f.write("Read-only history of this builder's harness versions (tags %s).\n"
                    "versions/<tag>/ are the exact committed trees; diffs/ are git diffs between consecutive versions;\n"
                    "history.bundle can be cloned into a scratch directory: git clone history.bundle /work/scratch/history\n"
                    "You cannot commit or push: the controller commits your delivered /work/candidate as the next version.\n"
                    % ", ".join(tags))
        bundle_ok = subprocess.run(["git", "-C", str(self.path), "bundle", "verify", str((dest / "history.bundle").resolve())],
                                   capture_output=True, env=_env()).returncode == 0
        write_json(dest / "release_manifest.json", {"tags": tags, "files": tree_manifest(dest), "bundle_sha256": file_hash(dest / "history.bundle"),
                                                    "bundle_verified": bundle_ok})
        return tags
