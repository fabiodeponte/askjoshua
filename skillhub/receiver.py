"""Receives the skills that Joshua users share, on the joshua.earth server. It only receives: it accepts a skill, runs the automatic
checks, and files it as pending for review. Nothing is published from here; review.py (run on your Mac) decides what goes in a release.

Runs on 127.0.0.1:8765 behind the web server, which passes https://ask.joshua.earth/skills/submit to it (see install-server.sh)."""
import json
import pathlib
import re
import sys
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import skillcheck  # noqa: E402

DATA = pathlib.Path("/var/lib/joshua-skills")
PENDING, PUBLISHED = DATA / "pending", DATA / "published.json"
LIMIT, WINDOW = 10, 3600   # at most 10 skills an hour from one address
MAX_BYTES = 40_000
_recent = defaultdict(deque)


def _published():
    try:
        return json.loads(PUBLISHED.read_text())  # the skills already in Joshua, uploaded by review.py, for the duplicate check
    except Exception:
        return []


class Handler(BaseHTTPRequestHandler):
    def _answer(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.rstrip("/") not in ("/skills/submit", "/submit"):
            return self._answer(404, {"error": "not found"})
        ip = (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip()
        q = _recent[ip]
        now = time.time()
        while q and now - q[0] > WINDOW:
            q.popleft()
        if len(q) >= LIMIT:
            return self._answer(429, {"error": "too many skills from here: try again in an hour"})
        size = int(self.headers.get("Content-Length") or 0)
        if size <= 0 or size > MAX_BYTES:
            return self._answer(413, {"error": "the skill is too long"})
        try:
            s = json.loads(self.rfile.read(size))
            skill = {k: str(s.get(k) or "")[:20000] for k in ("name", "description", "body", "install", "version")}
        except Exception:
            return self._answer(400, {"error": "not a skill"})
        if not skill["name"] or not skill["description"] or not skill["body"]:
            return self._answer(400, {"error": "a skill needs a name, a description and instructions"})
        problems = skillcheck.check(skill["name"], skill["description"], skill["body"])
        if any(level == "block" for level, _ in problems):
            return self._answer(422, {"error": "refused by the automatic checks: " + "; ".join(w for lv, w in problems if lv == "block")})
        others = _published() + [json.loads(f.read_text()) for f in sorted(PENDING.glob("*.json"))[-500:]]
        skill.update(received=time.strftime("%Y-%m-%d %H:%M:%S"), ip_hash=hex(hash(ip) & 0xFFFFFFFF), problems=problems,
                     duplicates=skillcheck.duplicates(skill, others))
        slug = re.sub(r"[^a-z0-9-]", "-", skill["name"].lower())[:60]
        PENDING.mkdir(parents=True, exist_ok=True)
        (PENDING / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}.json").write_text(json.dumps(skill, ensure_ascii=False, indent=1))
        q.append(now)
        return self._answer(200, {"ok": True, "duplicates": skill["duplicates"][:3]})

    def log_message(self, *a):
        pass  # no access log: addresses aren't kept


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
