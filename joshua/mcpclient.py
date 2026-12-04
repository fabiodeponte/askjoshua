"""MCP servers as Joshua's tools. MCP (Model Context Protocol) is the common way to plug a service into an AI assistant:
there are ready-made servers for Notion, GitHub, Google Drive, databases, maps and hundreds more. You list them in
Settings in the same format as Claude Desktop's config; Joshua starts them, asks each one for its tools, and gives
the model those tools like its own. A server you add runs on this computer with your permissions: add only ones you trust."""
import asyncio
import json
import keyword
import pathlib
import re
import threading
import types

HERE = pathlib.Path(__file__).parent
CONFIG = HERE / "memory" / "mcp.json"
EXAMPLE = {"mcpServers": {"filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", str(pathlib.Path.home() / "Documents")]},
                          "a-remote-server": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer YOUR-TOKEN"}}}}

TOOLS = {}    # tool name for the model → function
NAMES = []    # the same names, in a list Settings and the desks share (filled in place)
STATUS = {}   # server → "connecting…" | "N tools" | "error: …"
_loop = None
_sessions = {}
_stop = None
_lock = threading.Lock()


def config():
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    except Exception:
        return {"mcpServers": {}}


def save_config(text):
    """Check the text is a valid config, save it, and connect again. Returns an error message or ""."""
    try:
        data = json.loads(text or "{}")
    except Exception as e:
        return f"Not valid JSON: {e}"
    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        return 'The file must have an "mcpServers" object, like Claude Desktop\'s.'
    for name, s in servers.items():
        if not isinstance(s, dict) or not (s.get("command") or s.get("url")):
            return f"{name}: each server needs a \"command\" (with \"args\") or a \"url\"."
    CONFIG.parent.mkdir(exist_ok=True)
    CONFIG.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    CONFIG.chmod(0o600)  # it can hold tokens: readable only by you
    restart()
    return ""


def _pyname(s):
    s = re.sub(r"\W", "_", s)
    return s + "_" if keyword.iskeyword(s) or not s or s[0].isdigit() else s


TYPES = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict}


def _make(server, tool):
    """A Python function with the tool's name, parameters and description, so the model sees it like any other tool."""
    name = (_pyname(server) + "__" + _pyname(tool.name))[:64]
    schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {}  # 1.x / 2.x names
    props, required = schema.get("properties", {}), set(schema.get("required", []))
    order = [p for p in props if p in required] + [p for p in props if p not in required]
    params, ann, doc_args, rename = [], {}, [], {}
    for p in order:
        py = _pyname(p)
        rename[py] = p
        typ = props[p].get("type")
        typ = typ[0] if isinstance(typ, list) else typ
        ann[py] = TYPES.get(typ, str) if p in required else (TYPES.get(typ, str) | None)  # "| None": optional for the model too
        params.append(py if p in required else f"{py}=None")
        doc_args.append(f"    {py}: {(props[p].get('description') or '').strip()}")
    doc = (tool.description or tool.name).strip() + (f"\n(From the MCP server {server}.)") + ("\n\nArgs:\n" + "\n".join(doc_args) if doc_args else "")

    def run(**kw):
        return call(server, tool.name, {rename[k]: v for k, v in kw.items() if v is not None})

    src = f"def {name}({', '.join(params)}):\n    _args = dict(locals())\n    return _run(**_args)"
    scope = {"_run": run}
    exec(src, scope)
    fn = scope[name]
    fn.__doc__ = doc
    fn.__annotations__ = {**ann, "return": str}
    return name, fn


def _text(result):
    out = []
    for block in result.content or []:
        if getattr(block, "type", "") == "text":
            out.append(block.text)
        elif getattr(block, "type", "") == "resource" and getattr(block.resource, "text", None):
            out.append(block.resource.text)
        else:
            out.append(f"[{getattr(block, 'type', 'content')}]")
    structured = getattr(result, "structuredContent", None) or getattr(result, "structured_content", None)
    if structured and not out:
        out.append(json.dumps(structured, ensure_ascii=False))
    text = "\n".join(out) or "(no content)"
    return ("Error: " + text) if getattr(result, "isError", False) or getattr(result, "is_error", False) else text


def call(server, tool, args, timeout=120):
    session = _sessions.get(server)
    if not session or not _loop:
        return f"Error: the MCP server {server} isn't connected ({STATUS.get(server, 'not started')})."
    fut = asyncio.run_coroutine_threadsafe(session.call_tool(tool, args), _loop)
    return _text(fut.result(timeout=timeout))[:20000]


async def _serve(name, spec, ready):
    from contextlib import AsyncExitStack
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    async with AsyncExitStack() as stack:
        try:
            if spec.get("url"):
                import mcp.client.streamable_http as http
                if hasattr(http, "streamable_http_client"):  # MCP SDK 2.x
                    client = await stack.enter_async_context(http.create_mcp_http_client(headers=spec.get("headers") or {}))
                    streams = await stack.enter_async_context(http.streamable_http_client(spec["url"], http_client=client))
                else:  # 1.x
                    streams = await stack.enter_async_context(http.streamablehttp_client(spec["url"], headers=spec.get("headers") or {}))
                read, write = streams[0], streams[1]
            else:
                import os
                params = StdioServerParameters(command=spec["command"], args=[str(a) for a in spec.get("args", [])], env={**os.environ, **(spec.get("env") or {})})
                read, write = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(session.initialize(), 60)
            listed = await asyncio.wait_for(session.list_tools(), 60)
            with _lock:
                for tool in listed.tools:
                    tname, fn = _make(name, tool)
                    TOOLS[tname] = fn
                    if tname not in NAMES:
                        NAMES.append(tname)
            _sessions[name] = session
            STATUS[name] = f"{len(listed.tools)} tools"
        except BaseException as e:
            STATUS[name] = f"error: {str(e) or type(e).__name__}"[:300]
            return
        finally:
            ready.set()
        await _stop.wait()  # stay connected until Joshua stops or the config changes


def start(on_tools=None):
    """Connect to every server in the config, in a background thread. on_tools(TOOLS) is called once they're in."""
    global _loop, _stop
    servers = config().get("mcpServers", {})
    if not servers:
        return
    try:
        import mcp  # noqa: F401
    except ImportError:
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mcp"], timeout=300)
    ready = {n: threading.Event() for n in servers}

    def main():
        global _loop, _stop
        _loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_loop)
        _stop = asyncio.Event()
        for n, spec in servers.items():
            STATUS[n] = "connecting…"
            _loop.create_task(_serve(n, spec, ready[n]))
        _loop.run_forever()

    threading.Thread(target=main, daemon=True, name="mcp").start()

    def wait():
        for e in ready.values():
            e.wait(90)
        if on_tools:
            on_tools(TOOLS)

    threading.Thread(target=wait, daemon=True).start()


def restart(on_tools=None):
    """Disconnect everything and connect again with the saved config."""
    global _loop
    if _loop and _stop:
        _loop.call_soon_threadsafe(_stop.set)
        _loop.call_soon_threadsafe(_loop.stop)
    with _lock:
        for n in list(TOOLS):
            TOOLS.pop(n)
        NAMES.clear()
    _sessions.clear()
    STATUS.clear()
    _loop = None
    start(on_tools or _ON_TOOLS[0])


_ON_TOOLS = [None]


def status_html():
    import html
    servers = config().get("mcpServers", {})
    if not servers:
        return ""
    return "<ul class='vklist'>" + "".join(f"<li>{'✓' if 'tools' in STATUS.get(n, '') else '…' if 'connecting' in STATUS.get(n, 'connecting') else '✗'} "
                                            f"<b>{html.escape(n)}</b> · {html.escape(STATUS.get(n, 'connecting…'))}</li>" for n in servers) + "</ul>"
