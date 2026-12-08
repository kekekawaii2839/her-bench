"""Per-call journal of model calls and list-price cost estimates.

Every model call (executor, judge, builder) writes one small JSON file under the journal directory: reserved before
the request is sent, finished with status, wall time, token usage and transport metadata afterwards. Missing usage
is recorded as null, never as zero. Costs are estimated from official list prices without cache discounts: every
input token (uncached, cache write, cache read) is charged at the input price.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from .io import ProtocolError, numeric, read_json, utc_now, write_json

ROLES = {"executor", "judge", "builder"}
FINAL_STATUSES = {"completed", "failed", "timeout", "rejected_native_tool_activity"}

# USD per million tokens (input, output). Claude Haiku 5.5 is billed at a higher tier for prompts over 100K tokens.
PRICES = {
    "claude-opus-5-5": {"in": 4.0, "out": 20.0},
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "long": {"threshold": 100_000, "in": 0.50, "out": 2.50}},
    "gpt-6.1-sol": {"in": 2.00, "out": 10.00},
    "gpt-6-luna": {"in": 0.10, "out": 0.50},
    "kimi-k3": {"in": 3.00, "out": 15.00},
    "deepseek-flash": {"in": 0.15, "out": 0.60},  # off-peak price
    "gemini-3.8-flash": {"in": 0.75, "out": 3.75},
}


class CallLedger:
    """Journal directory: one ``<id>.json`` per call; ids are increasing integers (microseconds since the epoch)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def _new_id(self):
        cid = time.time_ns() // 1000
        while True:
            try:
                fd = os.open(self.path / f"{cid}.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                return cid
            except FileExistsError:
                cid += 1

    def reserve(self, *, role: str, model: str, effort: str, request_hash: str, artifact_directory: str) -> int:
        if role not in ROLES:
            raise ProtocolError("Unknown model-call role")
        cid = self._new_id()
        write_json(self.path / f"{cid}.json", {"id": cid, "status": "reserved", "role": role, "model": model,
                                                "reasoning_effort": effort, "request_hash": request_hash,
                                                "artifact_directory": artifact_directory, "reserved_at": utc_now()})
        return cid

    def finish(self, id: int, *, status: str, wall_seconds: float, usage: dict | None, metadata: dict):
        if status not in FINAL_STATUSES:
            raise ProtocolError("Unknown final call status")
        numeric(wall_seconds, "wall time")
        if usage is not None:
            for key, value in usage.items():
                numeric(value, key)
                if not float(value).is_integer():
                    raise ProtocolError("Token usage must be integral")
        p = self.path / f"{id}.json"
        rec = read_json(p)
        if rec.get("status") != "reserved":
            raise ProtocolError("Call missing or already finalized")
        rec.update(status=status, finished_at=utc_now(), wall_seconds=wall_seconds, usage=usage, metadata=metadata)
        write_json(p, rec)

    def read_all(self):
        rows = []
        for p in self.path.glob("*.json"):
            try:
                rows.append(read_json(p))
            except (OSError, ValueError, ProtocolError):
                continue
        return sorted(rows, key=lambda r: r.get("id", 0))


def tokens(attempt):
    """Token counts of one journal record: all input tokens (every cache class) and output tokens."""
    u = attempt.get("usage") or {}
    cached = int(u.get("cached_input_tokens") or 0)
    write = int(u.get("cache_write_input_tokens") or 0)
    if "uncached_input_tokens" in u:
        uncached = int(u["uncached_input_tokens"])
    elif str(attempt.get("model", "")).startswith("gpt-"):
        uncached = max(0, int(u.get("input_tokens") or 0) - cached)  # OpenAI input_tokens already include cached tokens
    else:
        uncached = int(u.get("input_tokens") or 0)
    out = int(u.get("output_tokens") or 0)
    return {"input_tokens_total": uncached + write + cached, "output_tokens": out,
            "uncached_input": uncached, "cache_write": write, "cache_read": cached}


def dollars(attempt):
    """List-price USD for one call (no cache discount); None if the model has no price."""
    p = PRICES.get(attempt.get("model"))
    if p is None:
        return None
    t = tokens(attempt)
    if "long" in p and t["input_tokens_total"] > p["long"]["threshold"]:
        p = p["long"]
    return (t["input_tokens_total"] * p["in"] + t["output_tokens"] * p["out"]) / 1e6
