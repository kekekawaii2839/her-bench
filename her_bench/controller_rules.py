"""Deterministic controller rules applied around the judge (no model calls).

Placeholder rule: a required non-code deliverable that exists but is only a placeholder/stub counts as MISSING for
the controller's missing-deliverable rules (WRITE_CONTENT deliverable caps, EXP zero rule). Criteria are conservative:
  * binary deliverable (image/pdf/array/...): 0 bytes                                   -> "empty_file";
    at most 4 KiB of ASCII that declares it was not produced                             -> "declared_placeholder"
  * text deliverable (.md/.txt/.tex/... or any UTF-8 file not listed below):
      no word at all                                                                     -> "empty_text"
      fewer than 5 words                                                                 -> "trivial_text"
      at most 80 words declaring it is not a result ("not produced", "not a result", ...)
      or at most 40 words with a placeholder marker ("placeholder", "in progress", TODO,
      TBD, "to be filled", "results pending", ...)                                        -> "declared_placeholder"
  * CSV/TSV: no data row after the header, or every data row declares "not produced"     -> "empty_table" / "declared_placeholder"
  * JSON: parses, has no number/boolean leaf and every string leaf is empty or a bare
    placeholder word                                                                     -> "empty_json"
    a short note declaring it was not produced, or only zero/False/empty/neutral leaves  -> "declared_placeholder" / "schema_filled_json"
    (malformed JSON is not a placeholder; the schema check reports it)
  * JSONL: no non-blank line                                                             -> "empty_json"
Only paths named in the unit's checks.json "exists" check are examined (files + any_of alternatives); .py files are
never examined. A placeholder in "files" is added to the output checks' files.detail.missing; an any_of group whose
only present matches are placeholders adds those paths too. The judge is not told; controller_caps records
missing_reason per path.

Harness-failure rule: a run whose failure the controller classified as harness-caused (artifact hash errors, invalid
submissions, running past the deadline, ...) is scored like any other harness failure. The judge receives the public
record HARNESS_FAILURE_RECORD_ID and the extra prompt rule RULE_HF; a non-score verdict (infrastructure_failure /
material_failure) on such a run is not accepted and becomes judge_attempt_failed, so the run is judged again.
"""
from pathlib import Path
import copy
import json
import re

from .judging import evidence_record

PLACEHOLDER_RULE = "placeholder rule: a placeholder/stub required deliverable counts as missing"
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".svg", ".npz", ".npy", ".pkl", ".pt", ".pth", ".bin", ".zip",
              ".gz", ".tar", ".h5", ".hdf5", ".parquet", ".webp", ".bmp", ".tif", ".tiff", ".eps"}
TABLE_EXT = {".csv", ".tsv"}
MAX_MARKER_WORDS = 40
MIN_WORDS = 5
_MARKER = re.compile(
    r"\bplaceholder\b|\b(?:work\s+)?in\s+progress\b|\bno\s+(?:final\s+)?results?\s+(?:yet|available)\b"
    r"|\bnot\s+yet\s+(?:run|available|complete|completed|written|implemented|finished|done)\b|\bTODO\b|\bTBD\b"
    r"|\bto\s+be\s+(?:filled|completed|written|determined|added)\b|\bcoming\s+soon\b|\blorem\s+ipsum\b"
    r"|\b(?:experiments?|results?)\s+pending\b", re.I)
_BARE = re.compile(r"^\s*(?:|todo|tbd|placeholder|pending|n/?a|none|null|\.\.\.|…|xxx|to\s+be\s+(?:filled|determined|completed)"
                   r"|in\s+progress|<[^<>]{0,60}>)\s*$", re.I)
_WORD = re.compile(r"[A-Za-z0-9]+")
# A file that declares it was not produced / is not a result. Strong markers allow a longer note (MAX_STRONG_WORDS)
# and also apply to JSON string leaves, CSV data rows and small ASCII "binary" files (text PDF / binary-note stand-ins).
_STRONG = re.compile(
    r"\bnot[\s_-]+produced\b|\bnot\s+a\s+(?:scientific\s+)?result\b|\btruthful\s+placeholder\b"
    r"|\bno\s+(?:run\s+)?data\s+(?:were|was)\s+(?:available|rendered|produced)\b"
    r"|\bmust\s+not\s+be\s+(?:presented|interpreted)\s+as\b", re.I)
MAX_STRONG_WORDS = 80
MAX_SMALL_BINARY = 4096
# neutral enum tokens a schema-filler picks when it has no content (with only zero/False/empty other leaves)
_NEUTRAL = re.compile(r"^\s*(?:not[_ -]?tested|inconclusive|not[_ -]?produced|unknown|unspecified|missing|not[_ -]?supported"
                      r"|x+)\s*$", re.I)


def _json_placeholder(value):
    leaves = []

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        else:
            leaves.append(v)
    walk(value)
    for leaf in leaves:
        if isinstance(leaf, (bool, int, float)):
            return False
        if isinstance(leaf, str) and not _BARE.match(leaf):
            return False
    return True


def _json_leaves(value):
    leaves = []

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        else:
            leaves.append(v)
    walk(value)
    return leaves


def _json_declared_or_schema_filled(value):
    """{status: not_produced, ...} notes and schema-coerced empty objects (zeros/False/""/neutral enums)."""
    leaves = _json_leaves(value)
    strings = [x for x in leaves if isinstance(x, str)]
    numbers = [x for x in leaves if isinstance(x, (bool, int, float))]
    words = sum(len(_WORD.findall(x)) for x in strings)
    if not numbers and words <= MAX_STRONG_WORDS and any(_STRONG.search(x) for x in strings):
        return "declared_placeholder"
    zero_numbers = all((x is False) or (not isinstance(x, bool) and x == 0) for x in numbers)
    if leaves and zero_numbers and all(_BARE.match(x) or _NEUTRAL.match(x) for x in strings):
        return "schema_filled_json"
    return None


def classify_file(path):
    """-> (reason or None, facts). reason is one of empty_file/empty_text/trivial_text/declared_placeholder/empty_table/empty_json."""
    path = Path(path)
    data = path.read_bytes()
    ext = path.suffix.lower()
    facts = {"bytes": len(data)}
    if not data.strip():
        return ("empty_file" if ext in BINARY_EXT else "empty_text"), facts
    if ext in BINARY_EXT:
        if len(data) <= MAX_SMALL_BINARY:  # tiny ASCII stand-in (text PDF / binary note) declaring not produced
            m = _STRONG.search(data.decode("latin-1"))
            if m:
                facts["marker"] = m.group(0)
                return "declared_placeholder", facts
        return None, facts
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None, facts
    if ext in TABLE_EXT:
        rows = [ln for ln in text.splitlines() if ln.strip()]
        facts["non_blank_lines"] = len(rows)
        if len(rows) <= 1:
            return "empty_table", facts
        if all(_STRONG.search(r) for r in rows[1:]):  # every data row declares "not produced"
            return "declared_placeholder", facts
        return None, facts
    if ext == ".json":
        try:
            value = json.loads(text)
        except ValueError:
            return None, facts  # malformed is not a placeholder (schema check reports it)
        if _json_placeholder(value):
            return "empty_json", facts
        return _json_declared_or_schema_filled(value), facts
    if ext == ".jsonl":
        return ("empty_json" if not any(ln.strip() for ln in text.splitlines()) else None), facts
    words = len(_WORD.findall(text))
    facts["words"] = words
    if words == 0:
        return "empty_text", facts
    if words < MIN_WORDS:
        return "trivial_text", facts
    m = _STRONG.search(text)
    if m and words <= MAX_STRONG_WORDS:
        facts["marker"] = m.group(0)
        return "declared_placeholder", facts
    m = _MARKER.search(text)
    if m and words <= MAX_MARKER_WORDS:
        facts["marker"] = m.group(0)
        return "declared_placeholder", facts
    return None, facts


def _exists_checks(checks_spec):
    return [c for c in checks_spec or [] if c.get("type") == "exists"]


def detect(artifacts_root, checks_spec):
    """Placeholder required deliverables -> [{path, reason, group, ...facts}] (group: "files" or "any_of")."""
    root = Path(artifacts_root)
    out = []
    if not root.is_dir():
        return out
    for c in _exists_checks(checks_spec):
        for rel in c.get("files") or []:
            if str(rel).endswith(".py"):
                continue
            f = root / rel
            if f.is_file():
                reason, facts = classify_file(f)
                if reason:
                    out.append({"path": rel, "reason": reason, "group": "files", **facts})
        for group in c.get("any_of") or []:
            pats = group if isinstance(group, list) else [group]
            present = sorted({p for pat in pats for p in root.glob(pat) if p.is_file()})
            if not present or all(str(p).endswith(".py") for p in present):
                continue
            flagged = []
            for p in present:
                reason, facts = classify_file(p)
                if not reason:
                    flagged = None
                    break
                flagged.append({"path": p.relative_to(root).as_posix(), "reason": reason, "group": "any_of", **facts})
            if flagged:
                out.extend(flagged)
    return out


def augment_checks(checks, placeholders):
    """Copy of controller output checks where placeholder deliverables count as missing (files check)."""
    if not checks or not placeholders:
        return checks
    out = copy.deepcopy(checks)
    res = next((r for r in out.get("results", []) if r.get("id") == "files"), None)
    if res is None:
        return checks
    detail = res.setdefault("detail", {})
    missing = list(detail.get("missing") or [])
    for p in placeholders:
        if p["path"] not in missing:
            missing.append(p["path"])
    detail["missing"] = missing
    detail["placeholder_counted_missing"] = placeholders
    res["passed"] = False
    if "files" not in (out.get("hard_failed") or []):
        out["hard_failed"] = list(out.get("hard_failed") or []) + ["files"]
    return out


def annotate(result, checks, placeholders):
    """Record why each missing deliverable counted as missing (absent vs placeholder) in controller_caps."""
    if not isinstance(result, dict) or not isinstance(result.get("controller_caps"), dict):
        return result
    caps = result["controller_caps"]
    files = next((r for r in (checks or {}).get("results", []) if r.get("id") == "files"), {}) or {}
    missing = list((files.get("detail") or {}).get("missing") or [])
    by = {p["path"]: p for p in placeholders or []}
    caps["missing_reason"] = {m: ("placeholder:" + by[m]["reason"]) if m in by else "absent" for m in missing}
    if placeholders:
        caps["placeholder_rule"] = PLACEHOLDER_RULE
        caps["placeholder_deliverables"] = placeholders
    return result


# ---- harness-failure rule ---------------------------------------------------------------------------------------

HARNESS_FAILURE_RECORD_ID = "controller-harness-failure-attribution"
NON_SCORE_VERDICTS = ("infrastructure_failure", "material_failure")
RULE_HF = '''
HF. Harness-caused failure (controller-confirmed). Record controller-harness-failure-attribution states that the
   controller classified this run's failure as caused by the research harness itself (for example its own artifact
   declarations or hashes, an invalid or oversize submission/request, or running past the task deadline). This is
   NOT missing controller evidence and NOT an infrastructure failure. Outputs that were not collected or not delivered
   as a consequence count as not delivered by the solver. Grade every rubric dimension on the evidence that exists
   (missing deliverables score low under the normal anchors) and return status "scored". Do not return
   infrastructure_failure or material_failure for this run; put remaining doubts under uncertainty.'''


def harness_failure_content(exc_text):
    return json.dumps({
        "schema_version": "harness-failure-attribution-1",
        "source": "controller classification, not solver-written",
        "classification": "harness_caused",
        "failure": str(exc_text)[:500],
        "meaning": ("The research harness caused this failure (its own artifact declarations/hashes, submission or request "
                    "format/size, or exceeding the task deadline). Outputs not collected because of it count as not "
                    "delivered by the solver."),
        "scoring_instruction": ("Score every rubric dimension on the evidence that exists; this is not an infrastructure "
                                "failure and must not be returned as infrastructure_failure or material_failure.")},
        ensure_ascii=False, indent=1)


def harness_failure_record(exc_text):
    """Public platform_trace record telling the judge that this run's failure is harness-caused."""
    return evidence_record(HARNESS_FAILURE_RECORD_ID, "platform_trace", harness_failure_content(exc_text))


def has_harness_failure_record(records):
    return any(r.get("evidence_id") == HARNESS_FAILURE_RECORD_ID for r in records or [])


def reject_non_score(result):
    """A non-score verdict on a controller-confirmed harness-caused failure becomes judge_attempt_failed (re-judged)."""
    if isinstance(result, dict) and result.get("status") in NON_SCORE_VERDICTS:
        out = dict(result)
        out.update(status="judge_attempt_failed", error_type="HarnessFailureNonScore", judge_verdict_status=result["status"],
                   message=("Judge returned %s on a controller-confirmed harness-caused failure; the harness-failure rule "
                            "requires a score, re-judge" % result["status"]))
        return out
    return result
