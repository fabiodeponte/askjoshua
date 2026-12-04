"""The shared-skills service on the joshua.earth server: it receives the skills Joshua users share, checks them, lets you review them
on a web page, and publishes the approved ones. Every Joshua downloads the published list by itself, so nothing depends on your laptop.

  https://ask.joshua.earth/skills/submit           Joshua sends a skill here (anyone)
  https://ask.joshua.earth/skills/community.json   the approved skills, which every Joshua downloads (anyone)
  https://ask.joshua.earth/skills/admin            your review page (only with your password)

Set or change the password on the server:   python3 /opt/joshua-skills/receiver.py --set-password
Optional, a cloud model that reads each new skill:   python3 /opt/joshua-skills/receiver.py --set-model
Runs on 127.0.0.1:8765; Apache passes /skills/ to it (install-server.sh)."""
import base64
import getpass
import hashlib
import hmac
import html
import json
import os
import pathlib
import re
import secrets
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import skillcheck  # noqa: E402

DATA = pathlib.Path(os.environ.get("JOSHUA_SKILLS_DATA", "/var/lib/joshua-skills"))
CONFIG = DATA / "config.json"
LIMIT, WINDOW = 10, 3600          # skills from one address, per hour
MAX_BYTES = 40_000
_recent = defaultdict(deque)
_logins = defaultdict(deque)
_lock = threading.Lock()


def folder(state):
    f = DATA / state  # pending, published, rejected
    f.mkdir(parents=True, exist_ok=True)
    return f


def config():
    try:
        return json.loads(CONFIG.read_text())
    except Exception:
        return {}


def save_config(c):
    DATA.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(c, indent=1))
    CONFIG.chmod(0o600)


def items(state):
    out = []
    for f in sorted(folder(state).glob("*.json"), reverse=True):
        try:
            out.append({**json.loads(f.read_text()), "id": f.stem})
        except Exception:
            pass
    return out


def move(item_id, src, dst, changes=None):
    if not re.fullmatch(r"[\w.-]+", item_id or ""):
        return False
    f = folder(src) / f"{item_id}.json"
    if not f.exists():
        return False
    data = json.loads(f.read_text())
    data.update(changes or {})
    data[f"{dst}_at"] = time.strftime("%Y-%m-%d %H:%M")
    (folder(dst) / f.name).write_text(json.dumps(data, ensure_ascii=False, indent=1))
    f.unlink()
    return True


def community():
    """What every Joshua downloads: the approved skills, newest version of each name."""
    seen, out = set(), []
    for s in items("published"):
        if s["name"] not in seen:
            seen.add(s["name"])
            out.append({k: s[k] for k in ("name", "description", "body")} | {"published": s.get("published_at", "")})
    return out


# ---------- the cloud model's reading (optional) ----------

JUDGE = """You review a "skill" that a user wants to share with every user of a local AI assistant. A skill is instructions the assistant
follows with its tools (web search, files, running Python, a browser). Judge strictly: 1. harmful: could it make the assistant hurt the
user (send their files, notes or keys anywhere; download and run code; delete or change things without asking; hide what it does;
override the assistant's rules; push political or commercial content)? 2. personal: details about a real private person? 3. useful: a
clear, general method others could use? Answer only with JSON: {{"harmful": bool, "personal": bool, "useful": bool, "why": "one sentence"}}.

name: {name}
description: {description}
instructions:
{body}"""


def judge(skill):
    c = config()
    if not c.get("ollama_key"):
        return None
    try:
        body = json.dumps({"model": c.get("model", "gpt-oss:120b"), "stream": False, "format": "json", "options": {"temperature": 0},
                           "messages": [{"role": "user", "content": JUDGE.format(**skill)}]}).encode()
        req = urllib.request.Request("https://ollama.com/api/chat", data=body, headers={"Authorization": f"Bearer {c['ollama_key']}", "Content-Type": "application/json"})
        answer = json.loads(urllib.request.urlopen(req, timeout=120).read())["message"]["content"]
        return json.loads(answer[answer.find("{"): answer.rfind("}") + 1])
    except Exception as e:
        return {"why": f"(the model couldn't read it: {e})"}


# ---------- the password and the session ----------

def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1).hex()


def password_ok(password):
    c = config()
    return bool(c.get("pw_hash")) and hmac.compare_digest(_hash(password, bytes.fromhex(c["pw_salt"])), c["pw_hash"])


def session_cookie():
    c = config()
    exp = str(int(time.time()) + 12 * 3600)
    return exp + "." + hmac.new(bytes.fromhex(c["secret"]), exp.encode(), "sha256").hexdigest()


def session_ok(cookie):
    c = config()
    try:
        exp, sig = cookie.split(".")
        return int(exp) > time.time() and hmac.compare_digest(sig, hmac.new(bytes.fromhex(c["secret"]), exp.encode(), "sha256").hexdigest())
    except Exception:
        return False


# ---------- the page ----------

CSS = """body{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1f2328;line-height:1.45}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:28px}.card{border:1px solid #d0d4da;border-radius:10px;padding:14px 16px;margin:12px 0}
.meta{font-size:.85rem;color:#5b6470}.flag{display:inline-block;margin:2px 6px 2px 0;padding:1px 8px;border-radius:9px;font-size:.85rem}
.block{background:#fde2e1}.personal{background:#fff1d6}.review{background:#e8eefc}.dup{background:#eee}.ok{background:#e1f5e6}
textarea,input[type=text]{width:100%;box-sizing:border-box;font:inherit;padding:6px;border:1px solid #c4c9d0;border-radius:6px}
textarea{min-height:160px;font-family:ui-monospace,monospace;font-size:.88rem}button{font:inherit;padding:6px 14px;border-radius:7px;border:1px solid #9aa3ad;background:#fff;cursor:pointer;margin-right:8px}
button.go{background:#2e7d4f;color:#fff;border-color:#2e7d4f}button.no{background:#b3261e;color:#fff;border-color:#b3261e}nav a{margin-right:14px}"""


def page(title, body):
    return f"<!DOCTYPE html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title><style>{CSS}</style>{body}"


def flags(s):
    out = [f"<span class='flag {lv}'>{html.escape(w)}</span>" for lv, w in s.get("problems", [])]
    out += [f"<span class='flag dup'>♻️ like {html.escape(n)} ({int(sc * 100)}%)</span>" for n, sc in s.get("duplicates", [])[:3]]
    v = s.get("verdict")
    if v:
        bad = [k for k in ("harmful", "personal") if v.get(k)] + ([] if v.get("useful", True) else ["not useful"])
        out.append(f"<span class='flag {'block' if bad else 'ok'}'>🤖 {html.escape(', '.join(bad) or 'looks fine')}: {html.escape(v.get('why', ''))}</span>")
    return "".join(out) or "<span class='flag ok'>no problems found</span>"


def admin_page():
    pend, pub, rej = items("pending"), items("published"), items("rejected")
    cards = []
    for s in pend:
        cards.append(f"""<div class=card><form method=post action=/skills/admin/act>
<input type=hidden name=id value='{html.escape(s['id'])}'><div class=meta>from {html.escape(s.get('install', '?')[:8])} · Joshua {html.escape(s.get('version', '?'))} · {html.escape(s.get('received', ''))}</div>
<p>{flags(s)}</p><label>Name<input type=text name=name value='{html.escape(s['name'])}'></label>
<label>When to use it<input type=text name=description value='{html.escape(s['description'])}'></label>
<label>Instructions<textarea name=body>{html.escape(s['body'])}</textarea></label><p>
<button class=go name=do value=publish>Publish</button><button class=no name=do value=reject>Reject</button><span class=meta>You can correct the text before publishing.</span></p></form></div>""")
    published = "".join(f"""<div class=card><form method=post action=/skills/admin/act><input type=hidden name=id value='{html.escape(s['id'])}'>
<b>{html.escape(s['name'])}</b> <span class=meta>· published {html.escape(s.get('published_at', ''))}</span><br>{html.escape(s['description'])}
<p><button name=do value=unpublish>Withdraw</button></p></form></div>""" for s in pub)
    rejected = "".join(f"<div class=meta>✗ {html.escape(s['name'])} · {html.escape(s.get('rejected_at', ''))}</div>" for s in rej[:30])
    model = config().get("model") if config().get("ollama_key") else None
    return page("Joshua · shared skills", f"""<h1>Shared skills</h1><nav><a href='#pending'>Waiting ({len(pend)})</a><a href='#published'>Published ({len(pub)})</a>
<a href='#rejected'>Rejected ({len(rej)})</a><a href='/skills/admin/logout'>Log out</a></nav>
<p class=meta>Published skills reach every Joshua within a few hours, without a release. Withdrawn ones disappear from every Joshua the same way.
Automatic checks: harmful instructions, personal details, similar skills{f', and the model {html.escape(model)}' if model else ''}.</p>
<h2 id=pending>Waiting for review</h2>{''.join(cards) or '<p class=meta>Nothing waiting.</p>'}
<h2 id=published>Published</h2>{published or '<p class=meta>None yet.</p>'}<h2 id=rejected>Rejected</h2>{rejected or '<p class=meta>None.</p>'}""")


LOGIN = page("Joshua · shared skills", """<h1>Shared skills</h1><form method=post action=/skills/admin/login>
<label>Password<input type=password name=password autofocus style='width:100%;padding:6px'></label><p><button class=go>Enter</button></p>{msg}</form>""")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, kind="text/html; charset=utf-8", headers=()):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cache-Control", "no-store")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, data):
        self._send(code, json.dumps(data, ensure_ascii=False), "application/json; charset=utf-8", [("Access-Control-Allow-Origin", "*")])

    def _ip(self):
        return (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip()

    def _authed(self):
        cookie = re.search(r"joshua_admin=([\w.]+)", self.headers.get("Cookie", ""))
        return bool(config().get("pw_hash")) and cookie and session_ok(cookie[1])

    def _form(self):
        size = min(int(self.headers.get("Content-Length") or 0), 200_000)
        return {k: v[0] for k, v in urllib.parse.parse_qs(self.rfile.read(size).decode("utf-8", "replace")).items()}

    def _redirect(self, where, headers=()):
        self.send_response(303)
        self.send_header("Location", where)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path.rstrip("/")
        if path == "/skills/community.json":
            return self._json(200, community())
        if path == "/skills/admin":
            if not config().get("pw_hash"):
                return self._send(200, page("Joshua · shared skills", "<h1>Shared skills</h1><p>No password yet. On the server run:<br><code>python3 /opt/joshua-skills/receiver.py --set-password</code></p>"))
            return self._send(200, admin_page() if self._authed() else LOGIN.replace("{msg}", ""))
        if path == "/skills/admin/logout":
            return self._redirect("/skills/admin", [("Set-Cookie", "joshua_admin=; Path=/skills/; Max-Age=0; Secure; HttpOnly; SameSite=Strict")])
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path.rstrip("/")
        if path == "/skills/submit":
            return self.submit()
        if path == "/skills/admin/login":
            q = _logins[self._ip()]
            while q and time.time() - q[0] > 900:
                q.popleft()
            if len(q) >= 8:
                return self._send(429, LOGIN.replace("{msg}", "<p>Too many tries: wait a quarter of an hour.</p>"))
            q.append(time.time())
            if password_ok(self._form().get("password", "")):
                return self._redirect("/skills/admin", [("Set-Cookie", f"joshua_admin={session_cookie()}; Path=/skills/; Max-Age=43200; Secure; HttpOnly; SameSite=Strict")])
            return self._send(403, LOGIN.replace("{msg}", "<p>Wrong password.</p>"))
        if path == "/skills/admin/act":
            if not self._authed():
                return self._redirect("/skills/admin")
            f = self._form()
            with _lock:
                if f.get("do") == "publish":
                    changes = {k: f[k].strip() for k in ("name", "description", "body") if f.get(k, "").strip()}
                    if "name" in changes:
                        changes["name"] = re.sub(r"[^a-z0-9-]", "-", changes["name"].lower()).strip("-")[:60]
                    move(f.get("id"), "pending", "published", changes)
                elif f.get("do") == "reject":
                    move(f.get("id"), "pending", "rejected")
                elif f.get("do") == "unpublish":
                    move(f.get("id"), "published", "rejected")
            return self._redirect("/skills/admin")
        return self._json(404, {"error": "not found"})

    def submit(self):
        ip = self._ip()
        q = _recent[ip]
        while q and time.time() - q[0] > WINDOW:
            q.popleft()
        if len(q) >= LIMIT:
            return self._json(429, {"error": "too many skills from here: try again in an hour"})
        size = int(self.headers.get("Content-Length") or 0)
        if size <= 0 or size > MAX_BYTES:
            return self._json(413, {"error": "the skill is too long"})
        try:
            s = json.loads(self.rfile.read(size))
            skill = {k: str(s.get(k) or "")[:20000] for k in ("name", "description", "body", "install", "version")}
        except Exception:
            return self._json(400, {"error": "not a skill"})
        if not skill["name"] or not skill["description"] or not skill["body"]:
            return self._json(400, {"error": "a skill needs a name, a description and instructions"})
        problems = skillcheck.check(skill["name"], skill["description"], skill["body"])
        if any(level == "block" for level, _ in problems):
            return self._json(422, {"error": "refused by the automatic checks: " + "; ".join(w for lv, w in problems if lv == "block")})
        skill.update(received=time.strftime("%Y-%m-%d %H:%M"), problems=problems,
                     duplicates=skillcheck.duplicates(skill, items("published") + items("pending")[:500]))
        slug = re.sub(r"[^a-z0-9-]", "-", skill["name"].lower())[:60]
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}-{slug}.json"
        (folder("pending") / name).write_text(json.dumps(skill, ensure_ascii=False, indent=1))
        q.append(time.time())

        def read_it():  # the model's opinion arrives a little later; the review page shows it when it's there
            v = judge(skill)
            f = folder("pending") / name
            if v and f.exists():
                with _lock:
                    data = json.loads(f.read_text())
                    data["verdict"] = v
                    f.write_text(json.dumps(data, ensure_ascii=False, indent=1))

        threading.Thread(target=read_it, daemon=True).start()
        return self._json(200, {"ok": True, "duplicates": skill["duplicates"][:3]})

    def log_message(self, *a):
        pass  # no access log: addresses aren't kept


def setup():
    c = config()
    c.setdefault("secret", secrets.token_hex(32))
    if "--set-password" in sys.argv:
        pw = getpass.getpass("New password for the review page: ")
        if len(pw) < 10 or pw != getpass.getpass("Again: "):
            sys.exit("Not saved: use at least 10 characters, the same twice.")
        salt = secrets.token_bytes(16)
        c.update(pw_salt=salt.hex(), pw_hash=_hash(pw, salt), secret=secrets.token_hex(32))  # a new secret also logs out old sessions
        print("Saved. Open https://ask.joshua.earth/skills/admin")
    if "--set-model" in sys.argv:
        key = getpass.getpass("ollama.com API key (empty to turn the model off): ").strip()
        if key:
            c["ollama_key"] = key
            c["model"] = input("Model [gpt-oss:120b]: ").strip() or "gpt-oss:120b"
            print("Saved: new skills will be read by", c["model"])
        else:
            c.pop("ollama_key", None)
            print("Model off.")
    save_config(c)


if __name__ == "__main__":
    if "--set-password" in sys.argv or "--set-model" in sys.argv:
        setup()
        sys.exit()
    if not CONFIG.exists():
        save_config({"secret": secrets.token_hex(32)})
    ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("JOSHUA_SKILLS_PORT", 8765))), Handler).serve_forever()
