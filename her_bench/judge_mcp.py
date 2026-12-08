"""MCP evidence server for the judge (stdio, one process per judgment; no container or host tools).

The manifest is trusted controller configuration. Three tools are served:

* ``evidence_inventory`` lists the controller-listed records (all records when the listing is null); unlisted
  records stay readable by id;
* ``evidence_read`` returns character pages of at most ``PAGE_MAX`` characters with an exact receipt and a short
  ``ref`` (``R<n>``, n = order of the receipt's first appearance in this session). A full-page read whose
  remainder is at most ``TAIL_MERGE`` characters returns the remainder in the same page. Images are returned as
  MCP image content;
* ``evidence_search`` is a case-insensitive literal locator over text records. It returns positions and a short
  preview but no receipt, so its results can never be cited.

Every call is counted and the session state (receipts, read events, tool events) is written to the manifest's
``state_path`` after each call, so the controller can replay every receipt offline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from her_bench.io import ProtocolError, read_json, write_json  # noqa: E402
from her_bench.judging import EvidenceSession  # noqa: E402

PAGE_MAX = 12000
TAIL_MERGE = 2000
MAX_REQUEST_BYTES = 4 * 1024 * 1024
STR = {"type": "string"}


def tool(name, description, properties, required):
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": required, "additionalProperties": False}}


INVENTORY = tool("evidence_inventory", "List the frozen evidence identifiers, roles, visibility, hashes and line counts "
                 "(unlisted library documents are in lit-library-catalog and remain readable by id).", {}, [])
READ = tool("evidence_read", "Read at most %d characters of frozen evidence; follow next_char until needed coverage. Offsets address "
            "original text. Return exact receipt_id for citations. Images delivered as image, not base64 text. Several "
            "evidence_read calls may be issued in parallel." % PAGE_MAX,
            {"evidence_id": STR, "start_char": {"type": "integer", "minimum": 0},
             "max_chars": {"type": "integer", "minimum": 1, "maximum": PAGE_MAX}},
            ["evidence_id"])
SEARCH = tool("evidence_search", "Locate a case-insensitive literal substring in text evidence. Returns evidence ids, start_char "
              "positions and a short preview. It returns NO receipt and can never appear in refs: read the range with evidence_read and cite that receipt.",
              {"query": {"type": "string", "minLength": 3, "maxLength": 200},
               "evidence_id_prefix": STR, "max_results": {"type": "integer", "minimum": 1, "maximum": 30}}, ["query"])
TOOLS = [INVENTORY, READ, SEARCH]
TOOL_NAMES = [t["name"] for t in TOOLS]


def judge_session(records, max_text_chars):
    """Evidence session with the judge's page size and tail merge."""
    return EvidenceSession(records, max_text_chars=max_text_chars, page_max=PAGE_MAX, tail_merge=TAIL_MERGE)


class EvidenceTools:
    """Tool implementations over one frozen evidence manifest."""

    def __init__(self, manifest):
        if manifest.get("container"):
            raise ProtocolError("The judge evidence server has no container tools")
        self.manifest = manifest
        self.session = judge_session(manifest.get("records", []), manifest.get("max_text_chars", 180000))
        self.events = []
        self.image_returns = set()
        self.refs = {}
        self._lower = None
        self.max_calls = manifest.get("max_tool_calls", 80)
        if isinstance(self.max_calls, bool) or not isinstance(self.max_calls, int) or not 1 <= self.max_calls <= 500:
            raise ProtocolError("Invalid tool call cap")
        self.calls = 0
        allowed = manifest.get("allowed_tools")
        self.definitions = list(TOOLS)
        if allowed is not None:
            if (not isinstance(allowed, list) or not allowed or any(not isinstance(x, str) for x in allowed)
                    or len(set(allowed)) != len(allowed) or not set(allowed) <= set(TOOL_NAMES)):
                raise ProtocolError("Explicit server tool allowlist invalid")
            self.definitions = [t for t in TOOLS if t["name"] in allowed]
        listed = manifest.get("listed_evidence_ids")
        if listed is not None and (not isinstance(listed, list) or not set(listed) <= set(self.session.records)):
            raise ProtocolError("listed_evidence_ids must name released records")
        self.listed = None if listed is None else set(listed)
        self.save()

    def save(self):
        write_json(Path(self.manifest["state_path"]), {
            "receipts": self.session.receipts, "events": self.session.events, "tool_events": self.events,
            "image_results_returned": sorted(self.image_returns), "image_model_delivery_verified": False,
            "tool_calls": self.calls, "max_text_chars": self.session.max_text_chars,
            "returned_text_chars_with_repeats": self.session.text_chars, "container_identity": None})

    def _ref(self, receipt_id):
        if receipt_id not in self.refs:
            self.refs[receipt_id] = "R%d" % (len(self.refs) + 1)
        return self.refs[receipt_id]

    def call(self, name, args):
        definitions = {x["name"]: x for x in self.definitions}
        if name not in definitions or not isinstance(args, dict):
            raise ProtocolError("Tool not available")
        schema = definitions[name]["inputSchema"]
        if not set(args) <= set(schema["properties"]) or not set(schema["required"]) <= set(args):
            raise ProtocolError("Unexpected tool arguments")
        if self.calls >= self.max_calls:
            raise ProtocolError("Tool call allowance exhausted")
        self.calls += 1
        if name == "evidence_read":
            result = self.session.read_chars(**args)
            if result["media_type"].startswith("image/"):
                content = result.pop("content")
                self.image_returns.add(result["receipt_id"])
                self.events.append({"name": name, "arguments": args, "receipt_id": result["receipt_id"],
                                    "image_returned_as_mcp_content": True})
                self.save()
                payload = {"ref": self._ref(result["receipt_id"]), **result}
                return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)},
                                    {"type": "image", "mimeType": result["media_type"], "data": content}]}
            self.events.append({"name": name, "arguments": args, "receipt_id": result["receipt_id"]})
            result = {"ref": self._ref(result["receipt_id"]), **result}
        elif name == "evidence_inventory":
            inv = self.session.inventory()
            result = inv if self.listed is None else [x for x in inv if x["evidence_id"] in self.listed]
            self.events.append({"name": name, "arguments": args, "receipt_id": None, "returned": len(result)})
        else:
            result = self.search(**args)
            self.events.append({"name": name, "arguments": args, "receipt_id": None, "hits": len(result["hits"])})
        self.save()
        return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}

    def search(self, query, evidence_id_prefix="", max_results=20):
        q = query.lower()
        if len(q.strip()) < 3:
            raise ProtocolError("Query too short")
        if self._lower is None:
            self._lower = {k: r["content"].lower() for k, r in self.session.records.items() if r["media_type"] == "text/plain"}
        hits, truncated = [], False
        for k in sorted(self._lower):
            if evidence_id_prefix and not k.startswith(evidence_id_prefix):
                continue
            text, i = self._lower[k], self._lower[k].find(q)
            while i >= 0:
                if len(hits) >= max_results:
                    truncated = True
                    break
                raw = self.session.records[k]["content"]
                hits.append({"evidence_id": k, "start_char": i,
                             "preview_not_citable": raw[max(0, i - 60): i + len(q) + 80].replace("\n", " ")})
                i = text.find(q, i + len(q))
            if truncated:
                break
        return {"query": query, "hits": hits, "more_hits_exist": truncated,
                "note": "Locator only; this result has no receipt_id and must not appear in refs. Read the range with evidence_read and cite that receipt."}

    def close(self):
        self.save()


def serve(manifest, instream=None, outstream=None):
    inp = instream or sys.stdin.buffer
    out = outstream or sys.stdout.buffer
    tools = EvidenceTools(manifest)
    try:
        while True:
            line = inp.readline(MAX_REQUEST_BYTES + 1)
            if not line:
                break
            if len(line) > MAX_REQUEST_BYTES:
                raise ProtocolError("Oversize MCP request")
            req = json.loads(line)
            rid, method = req.get("id"), req.get("method")
            if rid is None:
                continue
            try:
                if method == "initialize":
                    result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                              "serverInfo": {"name": "mrhbench-bounded-v37", "version": "0.1.0"}}
                elif method == "ping":
                    result = {}
                elif method == "tools/list":
                    result = {"tools": tools.definitions}
                elif method == "tools/call":
                    result = tools.call(req["params"]["name"], req["params"].get("arguments", {}))
                else:
                    raise ProtocolError("Unsupported MCP method")
                response = {"jsonrpc": "2.0", "id": rid, "result": result}
            except Exception as e:
                if method == "tools/call":
                    response = {"jsonrpc": "2.0", "id": rid,
                                "result": {"content": [{"type": "text", "text": type(e).__name__ + ": " + str(e)}], "isError": True}}
                else:
                    response = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": str(e)}}
            out.write((json.dumps(response, ensure_ascii=False) + "\n").encode())
            out.flush()
    finally:
        tools.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    a = p.parse_args()
    serve(read_json(Path(a.manifest)))
