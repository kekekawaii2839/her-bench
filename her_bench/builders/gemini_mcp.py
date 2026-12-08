"""Controller MCP server for the Gemini CLI builder.

Gemini CLI parses a tool's JSON text reply as structured content and rejects a top-level JSON array, so
``container_list`` (which returns a bare list) is answered as ``{"entries": [...]}``. Every other tool, the tool
definitions, receipts, logging and container behaviour are those of ``her_bench.bounded_mcp`` unchanged.

Usage: ``python gemini_mcp.py --manifest <server_manifest.json>``
"""
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from her_bench import bounded_mcp as bm  # noqa: E402


class GeminiBoundedTools(bm.BoundedTools):
    def call(self, name, args):
        out = super().call(name, args)
        if name == "container_list" and isinstance(out, dict) and len(out.get("content", [])) == 1:
            item = out["content"][0]
            try:
                value = json.loads(item.get("text", ""))
            except ValueError:
                return out
            if isinstance(value, list):
                item["text"] = json.dumps({"entries": value}, ensure_ascii=False)
        return out


def wrap(text):
    """The reply text Gemini CLI receives for one container_list result."""
    value = json.loads(text)
    return json.dumps({"entries": value}, ensure_ascii=False) if isinstance(value, list) else text


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    a = p.parse_args(argv)
    bm.BoundedTools = GeminiBoundedTools
    bm.serve(bm.read_json(Path(a.manifest)))


if __name__ == "__main__":
    main()
