"""Tool-call repair: small local models often call tools badly. A wrong or misspelled tool name, arguments sent as a JSON
string, a parameter with the wrong name or type, a placeholder like web_search("..."), or a call written in the text
instead of as a call. Here each is fixed when the intent is clear, and otherwise answered with an error that says
exactly how to call the tool, so the model can try again instead of giving up."""
import difflib
import inspect
import json
import re

PLACEHOLDER = re.compile(r"^\s*(\.{3,}|…+|_+|<[^>]*>)?\s*$")  # "...", "…", "", "___", "<query>": not "." or "/", which are real folders
TEXT_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>|```(?:json|tool_call)?\s*(\{\s*\"(?:name|tool|function)\".*?\})\s*```", re.S)


def _fn(toolset, name):
    f = toolset.get(name)
    return f if callable(f) else None


def _signature(f):
    try:
        return inspect.signature(f)
    except (TypeError, ValueError):
        return None


def usage(toolset, name):
    """How to call a tool, for an error message: name(param: type, optional=default)."""
    sig = _signature(_fn(toolset, name)) if _fn(toolset, name) else None
    if not sig:
        return name + "(…)"
    parts = []
    for p in sig.parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        kind = getattr(p.annotation, "__name__", "") if p.annotation is not p.empty else ""
        parts.append(f"{p.name}" + (f": {kind}" if kind else "") + ("" if p.default is p.empty else f" = {p.default!r}"))
    return f"{name}({', '.join(parts)})"


def _name(toolset, name):
    """The tool meant: exact, then without a prefix (functions.web_search), then by case, then the closest spelling."""
    name = str(name or "").strip()
    if name in toolset:
        return name
    bare = re.sub(r"^(functions|tools|tool|default_api)[.:]", "", name)
    if bare in toolset:
        return bare
    lower = {k.lower(): k for k in toolset}
    if bare.lower() in lower:
        return lower[bare.lower()]
    close = difflib.get_close_matches(bare.lower(), list(lower), n=1, cutoff=0.75)
    return lower[close[0]] if close else None


def _args(raw):
    """Arguments as a dict, whatever shape they came in: a dict, a JSON string, or wrapped in "arguments"/"parameters"."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return {"_text": raw}
    raw = dict(raw or {})
    for wrap in ("arguments", "parameters", "args", "input"):
        if set(raw) == {wrap} and isinstance(raw[wrap], (dict, str)):
            return _args(raw[wrap])
    return raw


def _coerce(value, annotation):
    """"3" → 3 for an int parameter, "true" → True for a bool, a number → text for a str."""
    try:
        if annotation is int and not isinstance(value, bool):
            return int(float(value))
        if annotation is float:
            return float(value)
        if annotation is bool and isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes", "sì", "si", "on")
        if annotation is str and not isinstance(value, str):
            return value if value is None else json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
    except (TypeError, ValueError):
        pass
    return value


def fix(toolset, name, raw):
    """(tool name, arguments, error). error is None when the call can run; otherwise it's the message to send back to the model."""
    real = _name(toolset, name)
    if not real:
        return name, _args(raw), (f"Error: there is no tool called {name!r}. The tools you can use are: {', '.join(sorted(toolset))}. "
                                  "Call one of them, or answer directly.")
    args = _args(raw)
    f = _fn(toolset, real)
    sig = _signature(f) if f else None
    if sig:
        params = {p.name: p for p in sig.parameters.values() if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
        takes_any = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
        required = [n for n, p in params.items() if p.default is p.empty]
        if "_text" in args and len(required) == 1:  # arguments came as plain text: it's the one required parameter
            args = {required[0]: args.pop("_text")}
        fixed = {}
        for k, v in args.items():
            if k in params or takes_any:
                fixed[k] = v
                continue
            close = difflib.get_close_matches(k, list(params), n=1, cutoff=0.6)  # "querry" → "query", "url_" → "url"
            if close and close[0] not in args:
                fixed[close[0]] = v
            elif len(required) == 1 and required[0] not in args and required[0] not in fixed and isinstance(v, str):
                fixed[required[0]] = v  # the only parameter it needs, under another name ("q", "text", "search")
        args = {k: _coerce(v, params[k].annotation) if k in params else v for k, v in fixed.items()}
        missing = [n for n in required if n not in args]
        if missing:
            return real, args, f"Error: {real} needs {', '.join(missing)}. Call it like this: {usage(toolset, real)}."
    defaults = {p.name: p.default for p in sig.parameters.values()} if sig else {}
    texts = [v for k, v in args.items() if isinstance(v, str) and v != defaults.get(k)]  # a parameter's own default is a real value
    if texts and all(PLACEHOLDER.match(v) for v in texts):
        return real, args, (f"Error: you called {real} with a placeholder ({texts[0]!r}) instead of real values. "
                            f"Call it again with what you actually want, like this: {usage(toolset, real)}.")
    return real, args, None


def call(toolset, name, raw):
    """Run a tool call after repairing it. Returns (tool name, arguments, result text)."""
    real, args, error = fix(toolset, name, raw)
    if error:
        return real, args, error
    try:
        return real, args, str(toolset[real](**args))
    except TypeError as e:  # wrong arguments the repair couldn't guess
        return real, args, f"Error: {e}. Call it like this: {usage(toolset, real)}."
    except Exception as e:
        return real, args, f"Error: {e}"


def from_text(content, toolset):
    """Tool calls a model wrote in its answer instead of calling them: <tool_call>{…}</tool_call> or a ```json {"name": …}``` block.
    Returns [(name, arguments)] for the ones that name a real tool, and the text without them."""
    found = []
    for m in TEXT_CALL.finditer(content or ""):
        try:
            obj = json.loads(m.group(1) or m.group(2))
        except Exception:
            continue
        name = obj.get("name") or obj.get("tool") or obj.get("function")
        if isinstance(name, dict):  # {"function": {"name": …, "arguments": …}}
            obj, name = name, name.get("name")
        if _name(toolset, name):
            found.append((name, obj.get("arguments") or obj.get("parameters") or obj.get("args") or {}))
    rest = TEXT_CALL.sub("", content or "").strip() if found else content
    return found, rest
