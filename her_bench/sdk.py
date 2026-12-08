"""Controller-side budget, executor client and submission validation for the harness ABI.

Controller clients never expose private scoring data. Capability checks are not an OS sandbox; the harness runs in
its own task container.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

from .io import ProtocolError, digest, file_hash, BudgetExhausted

class Budget:
    def __init__(self, *, model_calls: int, tool_calls: int, wall_seconds: float):
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in (model_calls, tool_calls)):
            raise ProtocolError("Positive model/tool call limits required")
        if isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float)) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
            raise ProtocolError("Invalid wall-time limit")
        self.limits = {"model": model_calls, "tool": tool_calls}
        self.used = {"model": 0, "tool": 0}
        self.deadline = time.monotonic() + wall_seconds
        self.wall_limit = wall_seconds
        self.started_at = time.time()
        self.expires_at = self.started_at + wall_seconds
        self.cancelled = False

    @classmethod
    def from_task(cls, view, *, overrides=None):
        """One exact published budget. Never invent runtime-only default caps."""
        config = view.get("resources", {}).get("execution_budget")
        if not isinstance(config, dict) or set(config) != {"model_calls", "tool_calls", "wall_seconds"}:
            raise ProtocolError("Task must publish a complete execution_budget")
        if overrides is not None and overrides != config:
            raise ProtocolError("Runtime budget conflicts with published task budget")
        return cls(**config)

    def checkpoint(self):
        return {"limits": dict(self.limits), "used": dict(self.used), "wall_limit": self.wall_limit,
                "started_at": self.started_at, "expires_at": self.expires_at, "cancelled": self.cancelled}

    @classmethod
    def restore(cls, state):
        """Downtime counts. Restoring cannot grant new calls or extend deadline."""
        if set(state) != {"limits", "used", "wall_limit", "started_at", "expires_at", "cancelled"}:
            raise ProtocolError("Invalid budget checkpoint")
        obj = cls(model_calls=state["limits"]["model"], tool_calls=state["limits"]["tool"], wall_seconds=state["wall_limit"])
        if set(state["used"]) != {"model", "tool"} or any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= obj.limits[k] for k,v in state["used"].items()):
            raise ProtocolError("Invalid used-resource counters")
        if abs(state["expires_at"] - state["started_at"] - state["wall_limit"]) > .001:
            raise ProtocolError("Budget checkpoint deadline inconsistent")
        obj.used = dict(state["used"])
        obj.started_at, obj.expires_at, obj.cancelled = state["started_at"], state["expires_at"], state["cancelled"]
        obj.deadline = time.monotonic() + max(0, obj.expires_at - time.time())
        return obj

    def remaining(self):
        return {**{k + "_calls": self.limits[k] - self.used[k] for k in self.limits},
                "wall_seconds": max(0, self.deadline - time.monotonic()), "cancelled": self.cancelled}

    def consume(self, kind):
        if kind not in self.limits or self.cancelled or time.monotonic() >= self.deadline or self.used[kind] >= self.limits[kind]:
            if kind not in self.limits:
                raise ProtocolError("Unknown budget resource")
            raise BudgetExhausted("Task budget exhausted/cancelled")
        self.used[kind] += 1  # Failed attempts count, too.


class ExecutorClient:
    """Bound role: harness cannot select a provider role, model, or audit path."""
    def __init__(self, provider, budget, trace, image_registry=None):
        self._provider, self._budget, self._trace = provider, budget, trace
        self._image_registry = image_registry if image_registry is not None else {}

    def complete(self, request: dict, *, output_schema: dict, image_ids=None):
        images = []
        for key in image_ids or []:
            if key not in self._image_registry:
                raise ProtocolError("Image was not released by artifact.view_image")
            row = self._image_registry[key]
            p = Path(row["path"])
            if file_hash(p) != row["sha256"]:
                raise ProtocolError("Released image changed before model invocation")
            images.append(p)
        self._budget.consume("model")
        self._trace.append("executor_requested", {"request_hash": digest(request), "schema_hash": digest(output_schema)})
        try:
            result = self._provider.complete(request, output_schema=output_schema, role="executor", images=images,
                                             timeout_seconds=self._budget.remaining()["wall_seconds"], deadline_monotonic=self._budget.deadline)
        except Exception as exc:
            self._trace.append("executor_failed", {"type": type(exc).__name__})
            exc.provider_side = True  # counted provider attempt, distinct from broker prechecks
            raise
        self._trace.append("executor_completed", {"call_id": result["call_id"], "response_hash": digest(result["response"]), "usage": result["usage"]})
        return {key: copy.deepcopy(result[key]) for key in ("response", "call_id", "usage")}


def validate_submission(value, broker):
    if not isinstance(value, dict) or set(value) != {"status", "content", "artifacts", "omissions"}:
        raise ProtocolError("Submission requires status/content/artifacts/omissions")
    if value["status"] not in {"completed", "partial", "failed"} or not isinstance(value["content"], dict):
        raise ProtocolError("Invalid submission status/content")
    if not isinstance(value["omissions"], list) or any(not isinstance(x, str) for x in value["omissions"]):
        raise ProtocolError("Omissions must be text list")
    broker.verify_artifacts(value["artifacts"])
    return copy.deepcopy(value)
