"""Skills: small notes that teach Joshua how to do one thing. A skill is a folder with a SKILL.md file: between two
--- lines its name and a description that says WHEN to use it, then the instructions. The same format as Anthropic's
Agent Skills, so skills found on the web can be dropped in.
The model sees only each skill's name and description; when a request matches one, it calls use_skill and reads the
instructions. Joshua's own skills are in skills/ (updates may improve them); yours are in memory/skills/ and updates
never touch them. A skill of yours with the same name as one of Joshua's takes its place."""
import json, pathlib, re, shutil, zipfile

HERE = pathlib.Path(__file__).parent
JOSHUA = HERE / "skills"
MINE = HERE / "memory" / "skills"
OFF = MINE / "_off.json"  # the skills you turned off


def _parse(text):
    """(name, description, instructions) from a SKILL.md."""
    m = re.match(r"\s*---\s*\n(.*?)\n---\s*\n?(.*)", text, re.S)
    head, body = (m[1], m[2]) if m else ("", text)
    field = lambda k: (re.search(rf"^{k}\s*:\s*(.+)$", head, re.M) or [None, ""])[1].strip().strip("\"'")
    return field("name"), field("description"), body.strip()


def _off():
    try:
        return set(json.loads(OFF.read_text()))
    except Exception:
        return set()


def all_skills():
    """Every skill, Joshua's and yours, by name: {name: {name, description, body, folder, mine, on}}."""
    found, off = {}, _off()
    for root, mine in ((JOSHUA, False), (MINE, True)):
        for f in sorted(root.glob("*/SKILL.md")) if root.exists() else []:
            name, desc, body = _parse(f.read_text(encoding="utf-8", errors="replace"))
            name = name or f.parent.name
            found[name] = {"name": name, "description": desc, "body": body, "folder": f.parent, "mine": mine, "on": name not in off}
    return found


def enabled():
    return [s for s in all_skills().values() if s["on"]]


def prompt():
    """The line for each skill that's on, for the model's instructions: short, so many skills cost little."""
    on = enabled()
    if not on:
        return ""
    return ("\n\nSkills: you have notes on how to do some tasks. When a request matches a skill's description, first call use_skill with its name and "
            "follow what it says, with your usual tools.\n" + "\n".join(f"- {s['name']}: {s['description']}" for s in on))


LEARN = ("\n\nLearning: when you finish a task that took several steps and worked, and the same method would help next time (a procedure, "
         "the right sources, a format the user wants), ask the user in one short line whether to save it as a skill. Save it with save_skill only "
         "after they say yes. If a skill you followed turned out wrong or incomplete, propose to update it the same way.")


def save_skill(name: str, description: str, instructions: str) -> str:
    """Save a method as one of the user's skills, so it's used next time a request matches. Call it only after the user agreed.
    name: short, lowercase-with-dashes. description: one sentence saying when to use it (what kind of request).
    instructions: the method step by step: which tools, which sources, what to check, the format of the result, the mistakes to avoid.
    Saving with the name of an existing skill updates it."""
    saved = save(name, description, instructions, old=name)
    return f"Saved as the skill {saved}. The user can see, edit or turn it off on the Skills page."


def use_skill(name: str) -> str:
    """Read a skill's instructions before doing a task it describes. name: the skill's name, as listed under Skills."""
    s = all_skills().get(name.strip()) or next((x for x in all_skills().values() if x["name"].lower() == name.strip().lower()), None)
    if not s or not s["on"]:
        return f"There is no skill called {name}. Skills available: " + (", ".join(x["name"] for x in enabled()) or "none")
    extra = [p.name for p in s["folder"].iterdir() if p.name != "SKILL.md" and not p.name.startswith(".")]
    return (f"Skill {s['name']}. Follow these instructions:\n\n{s['body']}"
            + (f"\n\n(The skill's folder also has: {', '.join(extra)}, in {s['folder']}.)" if extra else ""))


def _slug(name):
    return re.sub(r"[^\w-]+", "-", name.strip().lower()).strip("-")[:60] or "skill"


def save(name, description, body, old=None):
    """Writes one of your skills. Editing one of Joshua's makes your own copy, which takes its place."""
    name = _slug(name)
    if not name or not description.strip() or not body.strip():
        raise ValueError("a skill needs a name, a description and instructions")
    if old and old != name and (MINE / _slug(old)).exists():  # renamed: the old folder moves with it
        (MINE / _slug(old)).rename(MINE / name) if not (MINE / name).exists() else shutil.rmtree(MINE / _slug(old))
    folder = MINE / name
    folder.mkdir(parents=True, exist_ok=True)
    desc = " ".join(description.split())
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {desc}\n---\n\n{body.strip()}\n", encoding="utf-8")
    return name


def remove(name):
    """Deletes one of your skills. Joshua's own can only be turned off (an update would bring them back)."""
    s = all_skills().get(name)
    if s and s["mine"]:
        shutil.rmtree(s["folder"], ignore_errors=True)


def switch(name, on):
    off = _off()
    off.discard(name) if on else off.add(name)
    MINE.mkdir(parents=True, exist_ok=True)
    OFF.write_text(json.dumps(sorted(off)))


def import_file(path):
    """A skill from a file: a SKILL.md, or a .zip with a skill folder inside (scripts and other files come along)."""
    p = pathlib.Path(path)
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            md = next((n for n in z.namelist() if n.endswith("SKILL.md") and not n.startswith("__MACOSX")), None)
            if not md:
                raise ValueError("the .zip has no SKILL.md")
            name = _slug(_parse(z.read(md).decode("utf-8", "replace"))[0] or pathlib.PurePosixPath(md).parent.name)
            base = md[: -len("SKILL.md")]
            folder = MINE / name
            folder.mkdir(parents=True, exist_ok=True)
            for n in z.namelist():
                if n.startswith(base) and not n.endswith("/") and ".." not in n:  # only the skill's own folder, and nothing outside it
                    out = folder / n[len(base):]
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(z.read(n))
            return name
    name, desc, body = _parse(p.read_text(encoding="utf-8", errors="replace"))
    return save(name or p.stem, desc, body)
