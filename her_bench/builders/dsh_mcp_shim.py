"""stdio shim between the dsh MCP client and the controller MCP server.

dsh spawns a stdio MCP server twice: a temporary probe process that only receives ``server/discover`` and is closed
when the server answers like a legacy server, then the serving process (initialize, tools/list, tools/call). The
controller MCP server attaches to one container session and must start exactly once, so this shim answers the probe
itself with the JSON-RPC "method not supported" error the server would return, without starting the server. The first
non-probe message starts the real server (argv after ``--``) and the shim then forwards stdin/stdout byte for byte
until EOF. It never interprets tool calls, adds no tools and holds no credentials.

Usage: ``python dsh_mcp_shim.py -- <server command...>``
"""
import json
import subprocess
import sys
import threading

PROBE_METHODS = {"server/discover"}


def _pump(src, dst):
    try:
        while True:
            chunk = src.read1(65536) if hasattr(src, "read1") else src.read(65536)
            if not chunk:
                break
            dst.write(chunk)
            dst.flush()
    except (OSError, ValueError):
        pass
    finally:
        try:
            dst.close()
        except OSError:
            pass


def main(argv, inp=None, out=None, err=None):
    if "--" not in argv or argv.index("--") == len(argv) - 1:
        sys.stderr.write("usage: dsh_mcp_shim.py -- <server command...>\n")
        return 2
    cmd = argv[argv.index("--") + 1:]
    inp = inp or sys.stdin.buffer
    out = out or sys.stdout.buffer
    err = err or sys.stderr
    while True:
        line = inp.readline()
        if not line:
            return 0  # probe connection closed before any serving message: the server was never started
        try:
            msg = json.loads(line)
        except ValueError:
            msg = None
        if isinstance(msg, dict) and msg.get("method") in PROBE_METHODS:
            if "id" in msg:
                out.write((json.dumps({"jsonrpc": "2.0", "id": msg["id"],
                                       "error": {"code": -32602, "message": "Unsupported MCP method"}}) + "\n").encode())
                out.flush()
            err.write("dsh-mcp-shim: answered %s probe without starting the server\n" % msg.get("method"))
            err.flush()
            continue
        break
    child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    child.stdin.write(line)
    child.stdin.flush()
    t_in = threading.Thread(target=_pump, args=(inp, child.stdin), daemon=True)
    t_out = threading.Thread(target=_pump, args=(child.stdout, out), daemon=True)
    t_in.start()
    t_out.start()
    t_out.join()
    try:
        return child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        child.kill()
        return child.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
