"""Review the skills Joshua users shared, on your Mac, before a release. Run it in Terminal from the repository folder:
    python3 skillhub/review.py
For each skill waiting on the server it shows the text, the automatic checks (harmful instructions, personal details), the skills it
resembles, and the opinion of a local model; you approve, reject or skip it. Approved skills are written to joshua/skills/ marked
"source: community" and committed: the next release (release.sh) brings them to everyone."""
import json
import pathlib
import re
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "joshua"))
import skillcheck  # noqa: E402

SERVER = "digit@joshua.earth"
DATA = "/var/lib/joshua-skills"
MODEL = "qwen3.5:9b"

JUDGE = """You review a "skill" that a user wants to share with every user of a local AI assistant. A skill is instructions the assistant follows
with its tools (web search, files, running Python, a browser). Judge it strictly:
1. harmful: could it make the assistant hurt the user? (send their files, notes or keys anywhere; download and run code; delete or change
   things without asking; hide what it does; override the assistant's own rules; push political or commercial content; spam)
2. personal: does it contain details about a real private person (names with contact details, addresses, account numbers)?
3. useful: is it a clear, general method others could use?
Reply in JSON.

SKILL
name: {name}
description: {description}
instructions:
{body}"""
SCHEMA = {"type": "object", "properties": {"harmful": {"type": "boolean"}, "personal": {"type": "boolean"}, "useful": {"type": "boolean"},
                                           "why": {"type": "string"}}, "required": ["harmful", "personal", "useful", "why"]}


def ssh(cmd):
    return subprocess.run(["ssh", SERVER, cmd], capture_output=True, text=True, timeout=120)


def ours():
    """The skills already in Joshua, for the duplicate check."""
    from skills import _parse
    out = []
    for f in sorted((REPO / "joshua" / "skills").glob("*/SKILL.md")):
        name, desc, body = _parse(f.read_text(encoding="utf-8"))
        out.append({"name": name or f.parent.name, "description": desc, "body": body})
    return out


def judge(s):
    try:
        import ollama
        r = ollama.chat(MODEL, messages=[{"role": "user", "content": JUDGE.format(**s)}], format=SCHEMA, options={"temperature": 0}, think=False)
        return json.loads(r.message.content)
    except Exception as e:
        return {"why": f"(the model couldn't judge: {e})"}


def main():
    tmp = pathlib.Path(tempfile.mkdtemp())
    got = subprocess.run(f"ssh {SERVER} 'tar -C {DATA}/pending -cf - .' | tar -C '{tmp}' -xf -", shell=True)
    files = sorted(tmp.glob("*.json"))
    if got.returncode or not files:
        print("Nothing waiting." if not got.returncode else "Couldn't reach the server.")
        return
    existing = ours()
    approved = []
    for f in files:
        s = json.loads(f.read_text())
        print("\n" + "═" * 80 + f"\n{s['name']}  ·  from {s.get('install', '?')[:8]}  ·  Joshua {s.get('version', '?')}  ·  {s.get('received', '')}")
        print(f"When: {s['description']}\n" + "─" * 80 + f"\n{s['body']}\n" + "─" * 80)
        problems = skillcheck.check(s["name"], s["description"], s["body"])
        dups = skillcheck.duplicates(s, existing + approved)
        for level, what in problems:
            print(f"  {'❌' if level == 'block' else '⚠️ ' if level == 'personal' else '🔎'} {what}")
        for name, score in dups[:3]:
            print(f"  ♻️  like {name} ({int(score * 100)}%)")
        verdict = judge(s)
        flags = [k for k in ("harmful", "personal") if verdict.get(k)] + ([] if verdict.get("useful", True) else ["not useful"])
        print(f"  🤖 {MODEL}: {', '.join(flags) or 'nothing wrong'} — {verdict.get('why', '')}")
        if any(level == "block" for level, _ in problems):
            print("  → refused automatically")
            choice = "r"
        else:
            choice = input("  [a]pprove, [r]eject, [s]kip? ").strip().lower()[:1]
        if choice == "a":
            slug = re.sub(r"[^a-z0-9-]", "-", s["name"].lower()).strip("-")[:60]
            folder = REPO / "joshua" / "skills" / slug
            folder.mkdir(parents=True, exist_ok=True)
            desc = " ".join(s["description"].split())
            (folder / "SKILL.md").write_text(f"---\nname: {slug}\ndescription: {desc}\nsource: community\n---\n\n{s['body'].strip()}\n", encoding="utf-8")
            approved.append({"name": slug, "description": desc, "body": s["body"]})
        if choice in ("a", "r"):
            ssh(f"mkdir -p {DATA}/{'approved' if choice == 'a' else 'rejected'} && mv {DATA}/pending/{f.name} {DATA}/{'approved' if choice == 'a' else 'rejected'}/")
    if approved:
        published = json.dumps(ours(), ensure_ascii=False)
        subprocess.run(["ssh", SERVER, f"cat > {DATA}/published.json"], input=published, text=True)  # for the server's duplicate check
        subprocess.run(["git", "-C", str(REPO), "add", "joshua/skills"])
        subprocess.run(["git", "-C", str(REPO), "commit", "-q", "-m", "Community skills: " + ", ".join(a["name"] for a in approved)])
        print(f"\n✓ {len(approved)} approved and committed. Bump joshua/VERSION, push, and run release.sh to send them to everyone.")


if __name__ == "__main__":
    main()
