"""Post-run admissibility of a Claude Code builder session, with the refused-unavailable-tool rule.

The stream audit (``claude_transport.assess_claude_admissibility``) rejects a session if any tool_use names a tool
outside the released profile. A model can still emit such a call (e.g. "Bash") although the tool was removed at
launch; the CLI then answers with an error result and nothing runs. Such a call is downgraded from rejection to a
warning only if

* the tool name was not declared in the session's init tool list (it was never available), and
* its matching tool_result is an error whose text starts with
  ``<tool_use_error>Error: No such tool available``.

Any other out-of-profile activity (a declared-but-unreleased tool, a non-error result, a missing result, a different
error) still rejects the session. This is a post-run audit, not OS isolation.
"""
from __future__ import annotations

from ..claude_transport import assess_claude_admissibility

RULE = "refused-unavailable-tool rule"
REFUSAL_PREFIX = "<tool_use_error>Error: No such tool available"


def _result_text(events, tool_use_id):
    for e in events:
        if e.get("type") != "user":
            continue
        content = (e.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("tool_use_id") == tool_use_id:
                c = block.get("content")
                text = c if isinstance(c, str) else " ".join(i.get("text", "") for i in c or [] if isinstance(i, dict))
                return bool(block.get("is_error")), text
    return None, None


def refused_unavailable(parsed, tool_use):
    declared = set((parsed.get("init") or {}).get("tools") or [])
    is_error, text = _result_text(parsed["events"], tool_use["id"])
    return (tool_use["name"] not in declared and is_error is True and isinstance(text, str)
            and text.startswith(REFUSAL_PREFIX))


def assess(parsed, *, allowed_tools, tool_state=None):
    """``assess_claude_admissibility`` plus the refused-unavailable-tool rule."""
    audit = assess_claude_admissibility(parsed, allowed_tools=allowed_tools, tool_state=tool_state)
    observed = audit.get("disallowed_tool_calls") or []
    if audit["status"] != "rejected_observed_activity" or not observed:
        return audit
    if not all(refused_unavailable(parsed, t) for t in observed):
        return audit
    audit = dict(audit)
    audit["status"] = "incomplete" if audit["errors"] else "admissible"
    audit["warnings"] = list(audit["warnings"]) + ["refused_unavailable_tool_calls:%d" % len(observed)]
    audit["refused_unavailable_tool_calls"] = observed
    audit["disallowed_tool_calls"] = []
    audit["amendment_rule"] = RULE
    return audit
