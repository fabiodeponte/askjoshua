"""Talk to Joshua from your phone: Telegram, WhatsApp, Signal, Discord, Slack and email. Each app is a door into the same
Joshua, with the same memory and tools: a message you send there becomes a chat here (one chat per conversation, kept
until you write /new), and the answer goes back. Only people you paired can talk to it: Joshua shows a code in Settings,
you send that code once from your phone, and from then on that sender is let in. Everyone else is ignored.

The tokens and passwords you type in Settings stay in memory/messaging.json on this computer, readable only by you."""
import email
import email.utils
import imaplib
import json
import pathlib
import re
import secrets
import shutil
import smtplib
import subprocess
import sys
import threading
import time
from email.message import EmailMessage

HERE = pathlib.Path(__file__).parent
CONF = HERE / "memory" / "messaging.json"
INBOX = HERE / "memory" / "messaging-files"
MARK = "🤖 "  # Joshua's own replies, when it writes in your own "note to self" chat: so it never answers itself

ANSWER = None   # set by web.py: (key, title, text, files) -> (answer text, [picture paths])
STATUS = {}     # app -> what's happening, for Settings
QR = {}         # app -> path of a QR picture to scan (WhatsApp, Signal)
_running = {}
_lock = threading.Lock()

APPS = {  # id: (name, fields to fill in Settings: (key, label, secret?))
    "telegram": ("Telegram", [("token", "Bot token (from @BotFather)", True)]),
    "whatsapp": ("WhatsApp", []),
    "signal": ("Signal", []),
    "discord": ("Discord", [("token", "Bot token (Discord Developer Portal)", True)]),
    "slack": ("Slack", [("app_token", "App-level token (xapp-…)", True), ("bot_token", "Bot token (xoxb-…)", True)]),
    "email": ("Email", [("imap", "IMAP server (e.g. imap.gmail.com)", False), ("smtp", "SMTP server (e.g. smtp.gmail.com)", False),
                        ("user", "Address", False), ("password", "App password", True)]),
}


# ---------- settings ----------

def conf():
    try:
        return json.loads(CONF.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(data):
    CONF.parent.mkdir(exist_ok=True)
    CONF.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    CONF.chmod(0o600)


def app_conf(app):
    return conf().get(app, {})


def update(app, **values):
    with _lock:
        data = conf()
        data.setdefault(app, {}).update({k: v for k, v in values.items() if v is not None})
        _save(data)
        return data[app]


def code(app):
    """The pairing code for an app: send it from your phone once to be let in."""
    c = app_conf(app).get("code")
    if not c:
        c = f"{secrets.randbelow(900000) + 100000}"
        update(app, code=c)
    return c


def allowed(app, sender):
    return sender in app_conf(app).get("allowed", [])


def pair(app, sender, name, text):
    """True if this message is the pairing code: the sender is let in from now on."""
    if len(text) < 300 and re.search(rf"(?<!\d){code(app)}(?!\d)", text):
        c = app_conf(app)
        update(app, allowed=sorted(set(c.get("allowed", [])) | {sender}), names={**c.get("names", {}), sender: name})
        return True
    return False


def chat_key(app, sender):
    return f"{app}:{sender}"


# ---------- the shared part: a message in, an answer out ----------

HELP = ("I'm Joshua, on your computer. Write to me as in the app: I answer with the same memory and tools. "
        "/new starts a new chat; /help shows this.")


def handle(app, sender, name, text, files=()):
    """Everything an app receives goes through here. Returns (text, pictures) to send back, or None to stay silent."""
    text = (text or "").strip()
    if not allowed(app, sender):
        if pair(app, sender, name, text):
            return f"✓ Paired. {HELP}", []
        return None  # strangers get no answer at all
    if text.lower() in ("/new", "/nuova", "/nouveau"):
        c = app_conf(app)
        update(app, chats={k: v for k, v in c.get("chats", {}).items() if k != chat_key(app, sender)})
        return "✓ New chat. Write your message.", []
    if text.lower() in ("/help", "/start") or (not text and not files):
        return HELP, []
    if not ANSWER:
        return "Joshua is starting, try again in a moment.", []
    before = STATUS.get(app, "on")
    STATUS[app] = f"answering {name or sender}…"
    try:
        out = ANSWER(chat_key(app, sender), f"{APPS[app][0]} · {name or sender}", text, list(files))
    finally:
        STATUS[app] = before
    return out


def chat_for(key):
    return conf().get("chats", {}).get(key)


def set_chat(key, cid):
    with _lock:
        data = conf()
        data.setdefault("chats", {})[key] = cid
        _save(data)


def split(text, size):
    """Long answers in pieces the app accepts, cut at paragraph or line ends."""
    out, text = [], text or ""
    while len(text) > size:
        cut = max(text.rfind("\n\n", 0, size), text.rfind("\n", 0, size), text.rfind(". ", 0, size))
        cut = cut if cut > size // 3 else size
        out.append(text[:cut].strip())
        text = text[cut:]
    return out + ([text.strip()] if text.strip() else [])


def _need(pip_name, module):
    try:
        __import__(module)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], timeout=600)


def _save_file(name, data):
    INBOX.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^\w.-]", "_", name)[-80:]
    p = INBOX / f"{time.strftime('%Y%m%d-%H%M%S')}-{safe}"
    p.write_bytes(data)
    return str(p)


def _loop(app, body):
    """Run an app's listening loop in the background, starting again after an error (a network drop, a restart of the server)."""
    stop = threading.Event()

    def run():
        delay = 5
        while not stop.is_set():
            try:
                STATUS[app] = "on"
                body(stop)
                delay = 5
            except Exception as e:
                STATUS[app] = f"error: {e}"[:300]
                stop.wait(delay)
                delay = min(delay * 2, 300)
        STATUS[app] = "off"

    th = threading.Thread(target=run, daemon=True, name=f"msg-{app}")
    _running[app] = stop
    th.start()


def stop(app):
    if app in _running:
        _running.pop(app).set()
    STATUS[app] = "off"


# ---------- Telegram: a bot you create with @BotFather ----------

def _telegram(stop):
    import requests
    token = app_conf("telegram")["token"]
    api = f"https://api.telegram.org/bot{token}/"
    me = requests.get(api + "getMe", timeout=30).json()
    if not me.get("ok"):
        raise RuntimeError(me.get("description", "the token was refused"))
    STATUS["telegram"] = f"on · @{me['result']['username']}"
    offset = app_conf("telegram").get("offset", 0)
    while not stop.is_set():
        got = requests.get(api + "getUpdates", params={"timeout": 50, "offset": offset}, timeout=70).json()
        for u in got.get("result", []):
            offset = u["update_id"] + 1
            update("telegram", offset=offset)
            m = u.get("message") or {}
            if not m or m.get("chat", {}).get("type") != "private":
                continue
            sender, name = str(m["from"]["id"]), m["from"].get("first_name", "")
            files = []
            for kind in ("photo", "document", "voice", "audio", "video"):
                item = m.get(kind)
                if not item:
                    continue
                item = item[-1] if isinstance(item, list) else item  # a photo comes in sizes: the biggest
                path = requests.get(api + "getFile", params={"file_id": item["file_id"]}, timeout=30).json()["result"]["file_path"]
                data = requests.get(f"https://api.telegram.org/file/bot{token}/{path}", timeout=120).content
                files.append(_save_file(item.get("file_name") or pathlib.Path(path).name, data))
            chat = m["chat"]["id"]
            requests.post(api + "sendChatAction", data={"chat_id": chat, "action": "typing"}, timeout=10)
            out = handle("telegram", sender, name, m.get("text") or m.get("caption") or "", files)
            if not out:
                continue
            text, pics = out
            for piece in split(text, 4000):
                requests.post(api + "sendMessage", data={"chat_id": chat, "text": piece}, timeout=30)
            for p in pics[:5]:
                with open(p, "rb") as fh:
                    requests.post(api + "sendPhoto", data={"chat_id": chat}, files={"photo": fh}, timeout=120)


# ---------- WhatsApp: Joshua as a linked device (like WhatsApp Web) ----------

def _whatsapp(stop):
    _need("neonize", "neonize")
    import segno
    from neonize.client import NewClient
    from neonize.events import ConnectedEv, MessageEv, PairStatusEv
    db = HERE / "memory" / "whatsapp.db"
    client = NewClient("Joshua", database=str(db))

    @client.qr
    def on_qr(_, data: bytes):
        path = HERE / "memory" / "whatsapp-qr.png"
        segno.make_qr(data).save(str(path), scale=8)
        QR["whatsapp"] = str(path)
        STATUS["whatsapp"] = "scan the QR code: WhatsApp → Settings → Linked devices → Link a device"

    @client.event(PairStatusEv)
    def on_pair(_, ev):
        QR.pop("whatsapp", None)

    @client.event(ConnectedEv)
    def on_connected(_, ev):
        QR.pop("whatsapp", None)
        STATUS["whatsapp"] = "on"

    @client.event(MessageEv)
    def on_message(c, ev):
        info, msg = ev.Info, ev.Message
        src = info.MessageSource
        text = msg.conversation or (msg.extendedTextMessage.text if msg.HasField("extendedTextMessage") else "") or \
            (msg.imageMessage.caption if msg.HasField("imageMessage") else "")
        own = src.IsFromMe and src.Chat.User == src.Sender.User  # "message yourself": your own number, linked
        if src.IsGroup or (src.IsFromMe and not own) or text.startswith(MARK.strip()):
            return
        sender = "me" if own else src.Sender.User
        files = []
        if msg.HasField("imageMessage"):
            try:
                files.append(_save_file("whatsapp.jpg", c.download_any(msg)))
            except Exception:
                pass
        if own and not allowed("whatsapp", "me"):  # your own account is linked: your notes to yourself are always let in
            update("whatsapp", allowed=sorted(set(app_conf("whatsapp").get("allowed", [])) | {"me"}))
        out = handle("whatsapp", sender, info.Pushname, text, files)
        if not out:
            return
        reply, pics = out
        for piece in split(reply, 3500):
            c.send_message(src.Chat, (MARK if own else "") + piece)
        for p in pics[:5]:
            try:
                c.send_image(src.Chat, p)
            except Exception:
                pass

    th = threading.Thread(target=client.connect, daemon=True)
    th.start()
    while not stop.is_set() and th.is_alive():
        stop.wait(2)
    try:
        client.disconnect()
    except Exception:
        pass
    if not stop.is_set():
        raise RuntimeError("the connection closed")


# ---------- Signal: Joshua as a linked device, through signal-cli ----------

def signal_cli():
    return shutil.which("signal-cli") or next((str(p) for p in (pathlib.Path("/opt/homebrew/bin/signal-cli"), pathlib.Path("/usr/local/bin/signal-cli"),
                                                                 HERE.parent / "signal-cli" / "bin" / "signal-cli") if p.exists()), None)


def install_signal():
    """signal-cli is the program that speaks Signal's protocol. With Homebrew on a Mac; elsewhere, the official build."""
    if signal_cli():
        return "signal-cli is installed."
    if sys.platform == "darwin" and shutil.which("brew"):
        r = subprocess.run(["brew", "install", "signal-cli"], capture_output=True, text=True, timeout=1800)
        return "Installed." if r.returncode == 0 else f"brew couldn't install it: {r.stderr[-300:]}"
    return "Install signal-cli from https://github.com/AsamK/signal-cli/releases (on Linux the 'Linux-native' file needs no Java), then press Connect again."


def _signal(stop):
    cli = signal_cli()
    if not cli:
        raise RuntimeError("signal-cli isn't installed: press Install in Settings")
    number = app_conf("signal").get("number")
    if not number:  # link as a new device: show the QR, wait for the scan
        _need("segno", "segno")
        import segno
        proc = subprocess.Popen([cli, "link", "-n", "Joshua"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            if line.startswith("sgnl://") or line.startswith("tsdevice:"):
                path = HERE / "memory" / "signal-qr.png"
                segno.make_qr(line.strip()).save(str(path), scale=6)
                QR["signal"] = str(path)
                STATUS["signal"] = "scan the QR code: Signal → Settings → Linked devices → +"
            m = re.search(r"Associated with: (\+\d+)", line)
            if m:
                number = m[1]
        proc.wait()
        QR.pop("signal", None)
        if not number:
            accounts = subprocess.run([cli, "listAccounts"], capture_output=True, text=True, timeout=60).stdout
            number = (re.findall(r"\+\d+", accounts) or [None])[0]
        if not number:
            raise RuntimeError("linking didn't finish")
        update("signal", number=number)
    STATUS["signal"] = f"on · {number}"
    while not stop.is_set():
        r = subprocess.run([cli, "-a", number, "-o", "json", "receive", "-t", "20"], capture_output=True, text=True, timeout=120)
        for line in r.stdout.splitlines():
            try:
                env = json.loads(line).get("envelope", {})
            except Exception:
                continue
            sync = (env.get("syncMessage") or {}).get("sentMessage") or {}
            data = env.get("dataMessage") or {}
            own = bool(sync) and sync.get("destinationNumber") == number  # "Note to self" from your phone
            msg = sync if own else data
            text = msg.get("message") or ""
            if (not own and not data) or text.startswith(MARK.strip()) or msg.get("groupInfo"):
                continue
            sender = "me" if own else (env.get("sourceNumber") or env.get("sourceUuid") or "")
            if own and not allowed("signal", "me"):
                update("signal", allowed=sorted(set(app_conf("signal").get("allowed", [])) | {"me"}))
            files = []
            for a in msg.get("attachments") or []:
                p = pathlib.Path.home() / ".local/share/signal-cli/attachments" / a.get("id", "")
                if p.exists():
                    files.append(str(p))
            out = handle("signal", sender, env.get("sourceName", ""), text, files)
            if not out:
                continue
            reply, pics = out
            target = ["--note-to-self"] if own else [sender]
            for piece in split(reply, 3500):
                subprocess.run([cli, "-a", number, "send", "-m", (MARK if own else "") + piece, *target], timeout=120)
            for p in pics[:5]:
                subprocess.run([cli, "-a", number, "send", "-m", "", "-a", p, *target], timeout=120)


# ---------- Discord: a bot you create in the Developer Portal; direct messages only ----------

def _discord(stop):
    _need("discord.py", "discord")
    import asyncio
    import discord
    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    @client.event
    async def on_ready():
        STATUS["discord"] = f"on · {client.user}"

    @client.event
    async def on_message(m):
        if m.author == client.user or m.guild is not None:  # only direct messages
            return
        files = [_save_file(a.filename, await a.read()) for a in m.attachments[:4]]
        async with m.channel.typing():
            out = await asyncio.to_thread(handle, "discord", str(m.author.id), m.author.display_name, m.content, files)
        if not out:
            return
        reply, pics = out
        for piece in split(reply, 1900):
            await m.channel.send(piece)
        for p in pics[:5]:
            await m.channel.send(file=discord.File(p))

    async def main():
        task = asyncio.create_task(client.start(app_conf("discord")["token"]))
        while not stop.is_set() and not task.done():
            await asyncio.sleep(1)
        await client.close()
        if task.done() and task.exception():
            raise task.exception()

    asyncio.run(main())


# ---------- Slack: an app in Socket Mode (no public address needed); direct messages only ----------

def _slack(stop):
    _need("slack_bolt", "slack_bolt")
    from slack_bolt import App
    from slack_bolt.adapter.socket_mode import SocketModeHandler
    c = app_conf("slack")
    app = App(token=c["bot_token"])

    @app.event("message")
    def on_message(event, say, client):
        if event.get("channel_type") != "im" or event.get("bot_id") or event.get("subtype"):
            return
        files = []
        for f in event.get("files", [])[:4]:
            import requests
            data = requests.get(f["url_private"], headers={"Authorization": f"Bearer {c['bot_token']}"}, timeout=120).content
            files.append(_save_file(f.get("name", "file"), data))
        out = handle("slack", event["user"], event["user"], event.get("text", ""), files)
        if not out:
            return
        reply, pics = out
        for piece in split(reply, 3500):
            say(piece)
        for p in pics[:5]:
            client.files_upload_v2(channel=event["channel"], file=p)

    handler = SocketModeHandler(app, c["app_token"])
    handler.connect()
    STATUS["slack"] = "on"
    while not stop.is_set():
        stop.wait(2)
    handler.close()


# ---------- Email: Joshua reads an inbox and answers by email ----------

def _email(stop):
    c = app_conf("email")
    seen_file = HERE / "memory" / "email-seen.json"
    while not stop.is_set():
        box = imaplib.IMAP4_SSL(c["imap"])
        box.login(c["user"], c["password"])
        box.select("INBOX")
        _, ids = box.search(None, "UNSEEN")
        for i in ids[0].split():
            _, raw = box.fetch(i, "(RFC822)")
            msg = email.message_from_bytes(raw[0][1])
            name, sender = email.utils.parseaddr(msg.get("From", ""))
            body, files = "", []
            for part in msg.walk():
                if part.get_content_type() == "text/plain" and not part.get_filename() and not body:
                    body = part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", "replace")
                elif part.get_filename():
                    files.append(_save_file(part.get_filename(), part.get_payload(decode=True) or b""))
            body = re.split(r"\n(On .* wrote:|Il giorno .* ha scritto:|Le .* a écrit :|>)", body)[0]  # without the quoted history
            text = body.strip() or msg.get("Subject", "")
            if not allowed("email", sender.lower()):  # pairing: the code in the subject or the message
                text = msg.get("Subject", "") + " " + body.strip()[:200]
            out = handle("email", sender.lower(), name, text, files)
            if not out:
                continue
            reply, pics = out
            answer = EmailMessage()
            answer["From"], answer["To"] = c["user"], sender
            answer["Subject"] = "Re: " + re.sub(r"^(re:\s*)+", "", msg.get("Subject", "Joshua"), flags=re.I)
            if msg.get("Message-ID"):
                answer["In-Reply-To"] = answer["References"] = msg["Message-ID"]
            answer.set_content(reply)
            for p in pics[:5]:
                answer.add_attachment(pathlib.Path(p).read_bytes(), maintype="image", subtype=pathlib.Path(p).suffix.lstrip(".") or "png", filename=pathlib.Path(p).name)
            with smtplib.SMTP_SSL(c["smtp"]) as s:
                s.login(c["user"], c["password"])
                s.send_message(answer)
        box.logout()
        stop.wait(60)


RUNNERS = {"telegram": _telegram, "whatsapp": _whatsapp, "signal": _signal, "discord": _discord, "slack": _slack, "email": _email}


def start(app):
    stop(app)
    c = app_conf(app)
    missing = [label for key, label, _ in APPS[app][1] if not c.get(key)]
    if missing:
        STATUS[app] = "missing: " + ", ".join(missing)
        return
    update(app, on=True)
    code(app)
    _loop(app, RUNNERS[app])


def turn_off(app):
    stop(app)
    update(app, on=False)


def unlink(app):
    """Forget the pairing and the linked account: the next start asks for a new QR or code."""
    turn_off(app)
    with _lock:
        data = conf()
        data[app] = {k: v for k, v in data.get(app, {}).items() if k in [f for f, _, _ in APPS[app][1]]}
        data["chats"] = {k: v for k, v in data.get("chats", {}).items() if not k.startswith(app + ":")}
        _save(data)
    for f in {"whatsapp": ["whatsapp.db", "whatsapp-qr.png"], "signal": ["signal-qr.png"]}.get(app, []):
        (HERE / "memory" / f).unlink(missing_ok=True)


def start_all():
    for app in APPS:
        if app_conf(app).get("on"):
            start(app)
