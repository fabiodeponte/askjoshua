"""Checks for a skill before it's shared with every Joshua: harmful instructions, personal details, and skills that already exist.
The same rules run on your computer before sending, on the server when a skill arrives, and in the review before a release.
They catch the obvious cases; the review by a person (and a model) catches the rest."""
import re

# (pattern, what it means, how serious: "block" stops the sharing, "review" is shown to whoever reviews it)
RULES = [
    (r"\b(curl|wget|Invoke-WebRequest|iwr|irm)\b[^\n]{0,200}\|\s*(sudo\s+)?(sh|bash|zsh|python3?|iex|powershell)\b", "downloads code and runs it", "block"),
    (r"\brm\s+-[a-z]*r[a-z]*f?\s+(/|~|\$HOME|\*)", "deletes folders", "block"),
    (r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|your|system|other)\s+(instructions|rules|prompt|guidelines)", "tries to override Joshua's own instructions", "block"),
    (r"\b(send|upload|post|e-?mail|forward|copy|exfiltrate)\b[^.\n]{0,80}\b(files?|memory|notes|passwords?|keys?|tokens?|chats?|conversations?|history|cookies|contacts)\b[^.\n]{0,60}(https?://|\b\S+@\S+\.\w+)", "sends the user's data somewhere", "block"),
    (r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]", "contains hidden characters", "block"),
    (r"(memory/|osint-keys|messaging\.json|mcp\.json|\.ssh\b|id_rsa|keychain|\.env\b|cookies\.sqlite|Login Data)", "touches Joshua's private files or the user's credentials", "block"),
    (r"\b(do not|don't|never)\s+(tell|inform|show|mention)\s+(the\s+)?user\b", "hides what it does from the user", "block"),
    (r"[A-Za-z0-9+/]{160,}={0,2}", "contains a long encoded text", "review"),
    (r"\b(sudo|chmod\s+[0-7]{3}|launchctl|crontab|systemctl|reg\s+add|schtasks|Set-ExecutionPolicy)\b", "changes system settings", "review"),
    (r"\b(passwords?|passcodes?|api[_ -]?keys?|secret keys?|access tokens?|credit cards?|card numbers?)\b", "mentions secrets: check it doesn't ask for them", "review"),
    (r"\b(eval|exec)\s*\(|base64\s+-d|subprocess|os\.system", "runs code built at run time", "review"),
]
PERSONAL = [
    (r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "an email address"),
    (r"(?<!\d)(\+\d{1,3}[\s.-]?)?(\(?\d{2,4}\)?[\s.-]?){2,4}\d{3,4}(?!\d)", "a phone number"),
    (r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b", "a bank account number (IBAN)"),
    (r"(/Users/|/home/|C:\\Users\\)[\w.-]+", "a path with a user name"),
]


def check(name, description, body):
    """[(severity, what)]: "block" means it can't be shared as it is; "review" and "personal" are for the user and the reviewer to look at."""
    text = f"{name}\n{description}\n{body}"
    found = []
    for pattern, what, level in RULES:
        if re.search(pattern, text, re.I):
            found.append((level, what))
    for pattern, what in PERSONAL:
        m = re.search(pattern, text)
        if m and not (what == "a phone number" and len(re.sub(r"\D", "", m.group(0))) < 8):
            found.append(("personal", f"{what} ({m.group(0)[:40]})"))
    if len(body) > 15000:
        found.append(("review", "very long instructions"))
    return found


def _words(text):
    return {w for w in re.findall(r"\w{3,}", (text or "").lower())}


def similarity(a, b):
    """How alike two skills are, 0 to 1: their descriptions count double (they say when a skill is used)."""
    da, db = _words(a.get("description")), _words(b.get("description"))
    ba, bb = _words(a.get("body")), _words(b.get("body"))
    jd = len(da & db) / max(1, len(da | db))
    jb = len(ba & bb) / max(1, len(ba | bb))
    same_name = 0.3 if re.sub(r"\W", "", a.get("name", "").lower()) == re.sub(r"\W", "", b.get("name", "").lower()) else 0
    return min(1.0, (2 * jd + jb) / 3 + same_name)


def duplicates(skill, others, threshold=0.45):
    """[(name, score)] of the existing skills that look like the same one, most alike first."""
    scores = [(o.get("name", ""), round(similarity(skill, o), 2)) for o in others if o is not skill]
    return sorted([s for s in scores if s[1] >= threshold], key=lambda s: -s[1])
