"""Tools for the Verification desk: a model investigates a photo, a video or a source, choosing the checks itself.
The same checks as the Verify page (verify.py), plus services with an API: AI detectors, Google's reverse image search,
sanctions, company registers, leaks archives, domain records. Services that need a key work once you add it in
Settings; the keys stay in memory/osint-keys.json on this computer, readable only by you."""
import base64, datetime, html, json, os, pathlib, re, subprocess, sys, time, urllib.parse, urllib.request

import verify as v

HERE = pathlib.Path(__file__).parent
KEYS = HERE / "memory" / "osint-keys.json"
UA = {"User-Agent": "Joshua-verify/1.0 (local fact-checking assistant)"}

SERVICES = {  # id: (name, where to get the key, what the key looks like)
    "hive": ("Hive (AI and deepfake detector)", "https://thehive.ai", "the secret key"),
    "realitydefender": ("Reality Defender (deepfake detector)", "https://app.realitydefender.ai/settings/manage-api-keys", "the API key"),
    "sightengine": ("Sightengine (AI detector)", "https://dashboard.sightengine.com", "api_user:api_secret, with a colon between"),
    "vision": ("Google Cloud Vision (Google's reverse image search)", "https://console.cloud.google.com/apis/credentials", "an API key with Cloud Vision enabled"),
    "opensanctions": ("OpenSanctions (sanctions, politically exposed people)", "https://www.opensanctions.org/account/", "the API key (free for journalists)"),
    "opencorporates": ("OpenCorporates (company registers)", "https://opencorporates.com/pricing/", "the API token (free for journalists, on request)"),
    "aleph": ("Aleph Pro (OCCRP)", "https://aleph.occrp.org/settings", "the API key from your profile"),
    "openaleph": ("OpenAleph", "https://search.openaleph.org/settings", "the API key from your profile"),
}


def keys():
    try:
        return json.loads(KEYS.read_text())
    except Exception:
        return {}


def set_key(service, key):
    data = keys()
    if key.strip():
        data[service] = key.strip()
    else:
        data.pop(service, None)
    KEYS.parent.mkdir(exist_ok=True)
    KEYS.write_text(json.dumps(data, indent=1))
    KEYS.chmod(0o600)  # readable only by you


def _get(url, headers=None, timeout=40):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(headers or {})}), timeout=timeout).read() or b"null")


def _post(url, data=None, headers=None, files=None, timeout=90):
    """A POST with a JSON body, or multipart when files are given."""
    import requests
    if files:
        r = requests.post(url, data=data, files=files, headers={**UA, **(headers or {})}, timeout=timeout)
    else:
        r = requests.post(url, json=data, headers={**UA, **(headers or {})}, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
    return r.json()


def _file(name):
    import agent
    p = agent._path(name)
    if not p.exists():
        raise FileNotFoundError(f"There is no {name} in this chat's folder.")
    return p


def _rel(p):
    import agent
    return str(pathlib.Path(p).relative_to(agent._work()))


def _no_key(service):
    name, url, what = SERVICES[service]
    return f"{name}: no key. The user can add it in Settings → Verification services ({what}; get it at {url})."


# ---------- the tools ----------

def verification_services() -> str:
    """Which verification services are ready (their key is in Settings) and which are not. Call it first in an investigation."""
    k = keys()
    ready = [SERVICES[s][0] for s in SERVICES if k.get(s)]
    missing = [f"{SERVICES[s][0]} ({SERVICES[s][1]})" for s in SERVICES if not k.get(s)]
    return ("Ready: " + ("; ".join(ready) or "none") + ".\nWithout a key: " + ("; ".join(missing) or "none") +
            ".\nAlways available: media_fetch, media_forensics, video_keyframes, watermark_check (TikTok, OpenAI), reverse_image_search (TinEye, Bing), "
            "place_time_check, archive_lookup, domain_lookup, account_posts, open_by_hand, and web_search / read_page.")


def media_fetch(source: str) -> str:
    """Download a photo or video to check into this chat's folder, from a link (a post on Telegram, X, Instagram, TikTok, YouTube, Facebook, a news page,
    a direct file link). A Telegram album gives every picture at full size. Returns the file names and what the post says (caption, account, date)."""
    import agent
    out = []
    folder = agent._work() / ("verify-" + datetime.datetime.now().strftime("%H%M%S"))
    for n, (src, page) in enumerate(v.expand(source), 1):
        try:
            media, got = v.acquire(src, folder / str(n))
        except Exception as e:
            out.append(f"{n}. couldn't download {src}: {e}")
            continue
        got = {**got, **{k: x for k, x in page.items() if x}}
        size = ""
        if v.kind(media) == "image":
            from PIL import Image
            w, h = Image.open(media).size
            size = f", {w}×{h} pixels" + (" (small: a thumbnail or a compressed copy)" if min(w, h) < 500 else "")
        out.append(f"{n}. {_rel(media)} ({v.kind(media)}{size})")
        if n == 1:
            info = {k: got.get(k) for k in ("url", "site", "account", "account_url", "posted", "title", "caption", "views", "tags") if got.get(k)}
            out.append("   Post: " + json.dumps(info, ensure_ascii=False)[:2500])
    return "\n".join(out) or "Nothing found at that address."


def media_forensics(name: str) -> str:
    """Local forensic checks of a photo or video in this chat's folder (nothing leaves the computer): Content Credentials (C2PA), metadata
    (camera, software, dates, GPS, AI generator tags), global adjustments (brightness, saturation, sharpening), error level analysis, noise,
    copied areas, and each face compared with its surroundings. Saves the evidence pictures next to the file."""
    p = _file(name)
    folder = p.parent / (p.stem + "-forensics")
    folder.mkdir(exist_ok=True)
    found = [v.c2pa_check(p), v.metadata_check(p)]
    still = p
    if v.kind(p) == "video":
        frames = v.keyframes(p, folder, 6)
        still = frames[len(frames) // 2][1] if frames else None
    if still:
        found.append(v.global_edits(still))
    if v.kind(p) == "image":
        found += [v.ela(p, folder / "ela.jpg"), v.noise_map(p, folder / "noise.jpg"), v.copy_move(p, folder / "copied.jpg")]
    try:
        found += v.faces(p, folder)
    except Exception as e:
        found.append(v.finding("faces", "Faces", f"Couldn't examine faces: {e}", "error"))
    lines = []
    for f in found:
        pics = ", ".join(_rel(x) for x in f.get("images", []) if pathlib.Path(x).exists())
        lines.append(f"[{f['weight']}] {f['title']}: {f['text']}" + (f" (pictures: {pics})" if pics else ""))
    return "\n".join(lines) + "\n(weights: fake = points to AI or manipulation, real = to authenticity, edit = ordinary adjustments, info = neutral. No single check is proof.)"


def video_keyframes(name: str, most: int = 8) -> str:
    """Take one picture per scene from a video in this chat's folder, so they can be looked at (look_at_image), searched (reverse_image_search) or checked."""
    p = _file(name)
    folder = p.parent / (p.stem + "-frames")
    folder.mkdir(exist_ok=True)
    frames = v.keyframes(p, folder, max(1, min(int(most), 16)))
    return "\n".join(f"{t:.1f} s: {_rel(f)}" for t, f in frames) or "No frames could be read."


def ai_detectors(name: str) -> str:
    """Ask the AI-content and deepfake detectors that have a key (Hive, Reality Defender, Sightengine) about a photo or video in this chat's folder.
    The file is sent to those companies. Detectors are often wrong on small, compressed or edited copies: never rely on one alone."""
    p = _file(name)
    k, out = keys(), []
    if k.get("hive"):
        try:
            with open(p, "rb") as fh:
                got = _post("https://api.thehive.ai/api/v3/hive/ai-generated-and-deepfake-content-detection", data={}, files={"media": fh},
                            headers={"authorization": f"Bearer {k['hive']}"})
            frames = got.get("output", [])
            best = {}
            for fr in frames:
                for c in fr.get("classes", []):
                    best[c["class"]] = max(best.get(c["class"], 0), c.get("value", c.get("score", 0)))
            top = sorted(best.items(), key=lambda x: -x[1])
            main = {c: round(best.get(c, 0), 3) for c in ("ai_generated", "not_ai_generated", "deepfake") if c in best}
            gens = [f"{c} {s:.2f}" for c, s in top if c not in main and s > 0.2][:4]
            out.append(f"Hive ({len(frames)} frame(s)): {main}" + (f"; likely generators: {', '.join(gens)}" if gens else ""))
        except Exception as e:
            out.append(f"Hive: error {e}")
    else:
        out.append(_no_key("hive"))
    if k.get("sightengine"):
        try:
            user, secret = k["sightengine"].split(":", 1)
            url = "https://api.sightengine.com/1.0/video/check-sync.json" if v.kind(p) == "video" else "https://api.sightengine.com/1.0/check.json"
            with open(p, "rb") as fh:
                got = _post(url, data={"models": "genai", "api_user": user, "api_secret": secret}, files={"media": fh})
            if v.kind(p) == "video":
                scores = [f.get("type", {}).get("ai_generated", 0) for f in got.get("data", {}).get("frames", [])]
                out.append(f"Sightengine: AI-generated score per frame, highest {max(scores):.2f}, average {sum(scores) / len(scores):.2f}" if scores else f"Sightengine: {str(got)[:300]}")
            else:
                out.append(f"Sightengine: AI-generated score {got.get('type', {}).get('ai_generated')}")
        except Exception as e:
            out.append(f"Sightengine: error {e}")
    else:
        out.append(_no_key("sightengine"))
    if k.get("realitydefender"):
        try:
            v._need(("realitydefender", "realitydefender"))
            import asyncio, inspect
            from realitydefender import RealityDefender
            rd = RealityDefender(api_key=k["realitydefender"])
            got = rd.detect_file(str(p))
            if inspect.isawaitable(got):
                got = asyncio.run(got)
            got = got if isinstance(got, dict) else getattr(got, "__dict__", {"result": str(got)})
            out.append(f"Reality Defender: status {got.get('status')}, score {got.get('score')}" + (f"; models: {got.get('models')}" if got.get("models") else ""))
        except Exception as e:
            out.append(f"Reality Defender: error {e} (the free plan covers images only)")
    else:
        out.append(_no_key("realitydefender"))
    return "\n".join(out) + "\nScores near 1 mean 'AI', near 0 'not AI'. Ordinary edits (brightening, saturation, phone 'AI enhance') can raise them: compare with media_forensics."


def _online_text(service, p):
    shot = p.parent / f"{p.stem}-{service}.png"
    status, text = v.online(service, p, shot)
    name = v.ONLINE[service][0]
    if status != "OK":
        return f"{name}: couldn't get a result ({status}). Open {v.ONLINE[service][1]} by hand (open_by_hand)."
    text = re.sub(r"\n{2,}", "\n", text)
    return f"{name} (screenshot {_rel(shot)}):\n{text[:2500]}"


def watermark_check(name: str) -> str:
    """Look for invisible AI watermarks and provenance signals with TikTok's and OpenAI's public checkers, in Joshua's browser (the file is uploaded
    to them). 'No signal' proves nothing: each one only sees its own family of tools. SynthID (Google) needs the user: see open_by_hand."""
    p = _file(name)
    out = [_online_text("tiktok", p)]
    if v.kind(p) == "image":
        out.append(_online_text("openai", p))
    return "\n\n".join(out)


def reverse_image_search(name: str) -> str:
    """Where else does this picture appear online, and since when? Google's reverse search (through Cloud Vision, if its key is set), then TinEye
    and Bing in Joshua's browser. For a video, run it on its keyframes. Earlier copies with another place, date or story are the strongest sign of a misattributed picture."""
    p = _file(name)
    out = []
    k = keys()
    if k.get("vision"):
        try:
            body = {"requests": [{"image": {"content": base64.b64encode(p.read_bytes()).decode()}, "features": [{"type": "WEB_DETECTION", "maxResults": 30}]}]}
            got = _post("https://vision.googleapis.com/v1/images:annotate?key=" + urllib.parse.quote(k["vision"]), body)["responses"][0].get("webDetection", {})
            pages = [f"- {html.unescape(x.get('pageTitle', '') or '')[:120]} · {x.get('url')}" for x in got.get("pagesWithMatchingImages", [])[:20]]
            guess = ", ".join(x.get("label", "") for x in got.get("bestGuessLabels", []))
            ents = ", ".join(f"{x.get('description')}" for x in got.get("webEntities", [])[:10] if x.get("description"))
            out.append(f"Google (Cloud Vision): best guess: {guess or '-'}; related: {ents or '-'}; exact copies: {len(got.get('fullMatchingImages', []))}, "
                       f"partial: {len(got.get('partialMatchingImages', []))}.\nPages with this picture:\n" + ("\n".join(pages) or "none"))
        except Exception as e:
            out.append(f"Google (Cloud Vision): error {e}")
    else:
        out.append(_no_key("vision") + " Meanwhile: Google Lens by hand (open_by_hand).")
    for s in ("tineye", "bing"):
        out.append(_online_text(s, p))
    return "\n\n".join(out) + "\n\nOpen the most relevant pages (read_page) to find the earliest date and the original context."


def place_time_check(place: str, date: str, time: str = "") -> str:
    """The facts of a place on a day: coordinates, weather (Open-Meteo archive), sunrise and sunset, and, with a time (HH:MM local), the sun's height
    and direction, to compare with the light, shadows, clothes, vegetation and weather seen in the picture. date: YYYY-MM-DD."""
    where = v.geocode(place)
    if not where:
        return f"Couldn't find {place} on OpenStreetMap."
    lat, lon, name = where
    out = [f"{name} ({lat:.4f}, {lon:.4f})"]
    try:
        w = v.weather(lat, lon, date)
        out.append(f"{date}: {w['sky']}, {w['min']}–{w['max']} °C, rain {w['rain_mm']} mm, snow {w['snow_cm']} cm, clouds {w['clouds']}%, sunrise {w['sunrise']}, sunset {w['sunset']}")
    except Exception as e:
        out.append(f"Weather: couldn't get it ({e})")
    if time:
        hh, mm = map(int, time.split(":")[:2])
        utc = (datetime.datetime.fromisoformat(f"{date}T{hh:02d}:{mm:02d}") - datetime.timedelta(hours=round(lon / 15))).replace(tzinfo=datetime.timezone.utc)
        alt, az = v.sun(lat, lon, utc)
        out.append(f"At about {time} local (time zone estimated from longitude): sun {alt}° above the horizon, toward {az}° (0 = north); shadows point to {(az + 180) % 360}°." if alt > 0
                   else f"At about {time} local the sun was below the horizon ({alt}°): it was dark.")
    return "\n".join(out)


def archive_lookup(url: str) -> str:
    """The history of a web page in the Internet Archive (Wayback Machine): first and last saved copies and how many, with links to open them.
    Also the archive.today link (it can't be searched automatically). Use it to see a page before it was changed or deleted."""
    q = urllib.parse.urlencode({"url": url, "output": "json", "fl": "timestamp,original,statuscode", "collapse": "digest", "limit": 2000})
    rows = _get("https://web.archive.org/cdx/search/cdx?" + q) or []
    rows = rows[1:] if rows else []
    link = lambda r: f"https://web.archive.org/web/{r[0]}/{r[1]}"
    stamp = lambda r: f"{r[0][:4]}-{r[0][4:6]}-{r[0][6:8]} {r[0][8:10]}:{r[0][10:12]}"
    out = [f"Wayback Machine: {len(rows)} different saved versions."]
    if rows:
        out.append(f"First: {stamp(rows[0])} {link(rows[0])}")
        out.append(f"Last: {stamp(rows[-1])} {link(rows[-1])}")
    out.append(f"archive.today (by hand): https://archive.ph/newest/{url}")
    return "\n".join(out)


def domain_lookup(domain: str) -> str:
    """Who registered a website's domain and when (RDAP, the official successor of whois): creation and expiry dates, registrar, registrant if public,
    name servers. A news site created weeks before a story is a warning sign."""
    d = re.sub(r"^https?://", "", domain.strip()).split("/")[0].removeprefix("www.")
    got = _get("https://rdap.org/domain/" + d)
    ev = {e.get("eventAction"): e.get("eventDate", "")[:10] for e in got.get("events", [])}
    people = []
    for ent in got.get("entities", []):
        card = ent.get("vcardArray", [None, []])[1]
        nm = next((x[3] for x in card if x[0] in ("fn", "org") and x[3]), "")
        if nm:
            people.append(f"{'/'.join(ent.get('roles', []))}: {nm}")
    ns = ", ".join(n.get("ldhName", "") for n in got.get("nameservers", []))
    return (f"{d}: registered {ev.get('registration', '?')}, last changed {ev.get('last changed', '?')}, expires {ev.get('expiration', '?')}.\n"
            + ("\n".join(people) or "Registrant hidden (usual since GDPR).") + (f"\nName servers: {ns}" if ns else "") + f"\nStatus: {', '.join(got.get('status', []))}")


def account_posts(url: str) -> str:
    """The latest posts of an account or channel (YouTube, TikTok, X, Instagram, Telegram channel…): titles and dates, to judge its track record
    (does it often post AI content, old footage, propaganda?)."""
    m = re.match(r"https?://t\.me/(?:s/)?([\w_]+)", url)
    if m:  # Telegram's public web preview of a channel
        raw = urllib.request.urlopen(urllib.request.Request(f"https://t.me/s/{m[1]}", headers=UA), timeout=30).read().decode("utf-8", "replace")
        posts = re.findall(r'tgme_widget_message_text[^>]*>(.*?)</div>.*?<time[^>]+datetime="([^"]+)"', raw, re.S)
        return f"Telegram channel {m[1]}, latest posts:\n" + "\n".join(f"- {d[:10]}: {html.unescape(re.sub(r'<[^>]+>', ' ', t))[:200]}" for t, d in posts[-20:])
    v._need(("yt-dlp", "yt_dlp"))
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "playlistend": 30, "no_warnings": True}) as y:
        info = y.extract_info(url, download=False)
    items = info.get("entries") or []
    return f"{info.get('title') or info.get('uploader') or url}: {len(items)} recent posts\n" + "\n".join(
        f"- {e.get('upload_date') or ''} {e.get('title') or ''} {e.get('url') or ''}" for e in items[:30])


def sanctions_search(name: str) -> str:
    """Is a person, company or vessel on a sanctions list (EU, US, UK, UN, Russia-related lists…) or a politically exposed person? Searches OpenSanctions."""
    k = keys().get("opensanctions")
    if not k:
        return _no_key("opensanctions")
    got = _get("https://api.opensanctions.org/search/default?" + urllib.parse.urlencode({"q": name, "limit": 10}), {"Authorization": f"ApiKey {k}"})
    out = []
    for r in got.get("results", []):
        pr = r.get("properties", {})
        out.append(f"- {r.get('caption')} ({r.get('schema')}) · topics: {', '.join(pr.get('topics', []))} · countries: {', '.join(pr.get('country', []) or pr.get('nationality', []))} · "
                   f"lists: {', '.join(r.get('datasets', [])[:6])} · https://www.opensanctions.org/entities/{r.get('id')}/")
    return f"OpenSanctions, {got.get('total', {}).get('value', len(out))} results for {name}:\n" + ("\n".join(out) or "none") + "\nA same name is not the same person: check dates of birth, nationality, addresses."


def company_search(name: str, jurisdiction: str = "") -> str:
    """Companies and company officers (directors, secretaries) with this name in official company registers worldwide, through OpenCorporates.
    jurisdiction: optional code such as gb, it, us_de, ru."""
    k = keys().get("opencorporates")
    if not k:
        return _no_key("opencorporates")
    base = "https://api.opencorporates.com/v0.4/"
    q = {"q": name, "api_token": k, "per_page": 10, **({"jurisdiction_code": jurisdiction} if jurisdiction else {})}
    comp = _get(base + "companies/search?" + urllib.parse.urlencode(q)).get("results", {}).get("companies", [])
    offi = _get(base + "officers/search?" + urllib.parse.urlencode(q)).get("results", {}).get("officers", [])
    out = ["Companies:"] + [f"- {c['company']['name']} · {c['company']['jurisdiction_code']} {c['company']['company_number']} · {c['company'].get('current_status') or ''} · "
                            f"incorporated {c['company'].get('incorporation_date') or '?'} · {c['company'].get('opencorporates_url')}" for c in comp]
    out += ["Officers:"] + [f"- {o['officer']['name']} · {o['officer'].get('position') or ''} of {(o['officer'].get('company') or {}).get('name', '')} · "
                            f"{o['officer'].get('start_date') or '?'}–{o['officer'].get('end_date') or ''} · {o['officer'].get('opencorporates_url')}" for o in offi]
    return "\n".join(out)


def aleph_search(query: str) -> str:
    """Search leaks, company records, court files and investigations in OCCRP's Aleph Pro and in OpenAleph (whichever has a key): people, companies,
    addresses, phone numbers, vessels. Returns the matching records with their collection (the source)."""
    out = []
    for service, base in (("aleph", "https://aleph.occrp.org"), ("openaleph", "https://search.openaleph.org")):
        k = keys().get(service)
        if not k:
            out.append(_no_key(service))
            continue
        try:
            got = _get(f"{base}/api/2/entities?" + urllib.parse.urlencode({"q": query, "limit": 15}), {"Authorization": f"ApiKey {k}"})
            rows = [f"- {r.get('caption') or (r.get('properties', {}).get('name') or ['?'])[0]} ({r.get('schema')}) · {(r.get('collection') or {}).get('label', '')} · {base}/entities/{r.get('id')}"
                    for r in got.get("results", [])]
            out.append(f"{SERVICES[service][0]}: {got.get('total', len(rows))} results\n" + ("\n".join(rows) or "none"))
        except Exception as e:
            out.append(f"{SERVICES[service][0]}: error {e}")
    return "\n\n".join(out)


def open_by_hand(name: str) -> str:
    """Open the checkers that need the user (SynthID, Google Lens, Deepfake-o-Meter, Image Whisperer, Hive's site, Yandex) in the user's own browser,
    where they are signed in, and show the file in its folder, ready to drag in. Ask the user to tell you what each one says."""
    p = _file(name)
    import webbrowser
    checkers = [v.BY_HAND[k] for k in ("synthid", "lens", "deepfake-o-meter", "imagewhisperer", "hive", "yandex") if k in v.BY_HAND]
    for n, url, _ in checkers:
        webbrowser.open_new_tab(url)
        time.sleep(0.3)
    try:
        if sys.platform == "darwin":
            subprocess.run(["open", "-R", str(p)], timeout=10)
        elif sys.platform == "win32":
            subprocess.run(["explorer", "/select,", str(p)], timeout=10)
        else:
            subprocess.run(["xdg-open", str(p.parent)], timeout=10)
    except Exception:
        pass
    return ("Opened in the user's browser: " + ", ".join(n for n, _, _ in checkers) + f". The file {p.name} is shown in its folder. "
            "Ask the user to upload it to each site and tell you the results.")


TOOLS = [verification_services, media_fetch, media_forensics, video_keyframes, ai_detectors, watermark_check, reverse_image_search, place_time_check,
         archive_lookup, domain_lookup, account_posts, sanctions_search, company_search, aleph_search, open_by_hand]


# ---------- origin and geolocation (methods from YLE, SVT and NPR verification trainers) ----------

def crop_detail(name: str, left: float, top: float, right: float, bottom: float) -> str:
    """Cut out one searchable detail of a picture (a tower, a sign, a shop name, a logo, a plate) and enlarge it, to search it on its own with
    reverse_image_search: a crop finds a landmark that the whole picture doesn't. left, top, right, bottom: the box as fractions of the width
    and height, from 0 to 1 (e.g. 0.6, 0.1, 0.9, 0.5 for the upper right)."""
    from PIL import Image
    p = _file(name)
    img = Image.open(p).convert("RGB")
    w, h = img.size
    box = [max(0.0, min(1.0, float(x))) for x in (left, top, right, bottom)]
    if box[2] - box[0] < 0.02 or box[3] - box[1] < 0.02:
        return "The box is too small: give left < right and top < bottom, as fractions from 0 to 1."
    crop = img.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    if min(crop.size) < 600:  # enlarged so search engines see it well (it adds no detail that wasn't there)
        k = 600 / min(crop.size)
        crop = crop.resize((int(crop.width * k), int(crop.height * k)), Image.LANCZOS)
    n = len(list(p.parent.glob(p.stem + "-detail-*.jpg"))) + 1
    out = p.parent / f"{p.stem}-detail-{n}.jpg"
    crop.save(out, quality=92)
    return f"Saved {_rel(out)} ({crop.width}×{crop.height}). Search it with reverse_image_search, or look at it with look_at_image."


def map_links(latitude: float, longitude: float) -> str:
    """Links to see a place from every side: Google Maps satellite and Street View, Google Earth (3D, angles), Apple Maps, Mapillary
    (street photos by users), OpenStreetMap, and Esri Wayback (old satellite images: seasons, light and things that have changed).
    Give them to the user to compare with the picture."""
    la, lo = float(latitude), float(longitude)
    return "\n".join([
        f"Google Maps, satellite: https://www.google.com/maps/@{la},{lo},18z/data=!3m1!1e3",
        f"Google Street View: https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={la},{lo}",
        f"Google Earth (web, 3D): https://earth.google.com/web/@{la},{lo},300a,800d,35y,0h,60t,0r",
        f"Apple Maps: https://maps.apple.com/?ll={la},{lo}&t=k&z=18",
        f"Mapillary (street photos): https://www.mapillary.com/app/?lat={la}&lng={lo}&z=17",
        f"OpenStreetMap: https://www.openstreetmap.org/#map=18/{la}/{lo}",
        f"Esri Wayback (old satellite images): https://livingatlas.arcgis.com/wayback/#mapCenter={lo}%2C{la}%2C18",
        "Google Earth Pro on the computer has the most historical imagery: fly to the point and match the camera's angle and height."])


def overpass_query(query: str, max_points: int = 300) -> str:
    """Find places that match a description in OpenStreetMap, with an Overpass QL query you write: e.g. a gravel road next to a footbridge
    near a river, within 20 km of a town. Returns how many places match and their coordinates, saved to a file for satellite_sheet.
    Don't narrow too much: OpenStreetMap tagging is inconsistent (a main road can be tagged as a track, a road may not 'cross' the river on the map).
    Example: [out:json][timeout:60];(way["highway"="track"](around:20000,60.45,22.27);)->.a;way["bridge"](around:200.a);out center 300;"""
    import requests
    q = query.strip()
    if "[out:json]" not in q:
        q = "[out:json][timeout:90];" + q
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, headers=UA, timeout=180)
    if r.status_code != 200:
        return f"Overpass refused the query ({r.status_code}): {r.text[:400]}"
    pts = []
    for el in r.json().get("elements", []):
        la, lo = el.get("lat") or (el.get("center") or {}).get("lat"), el.get("lon") or (el.get("center") or {}).get("lon")
        if la and lo:
            pts.append((round(la, 6), round(lo, 6), (el.get("tags") or {}).get("name", "")))
    pts = list(dict.fromkeys(pts))[:max(1, min(int(max_points), 2000))]
    import agent
    out = agent._work() / f"places-{datetime.datetime.now():%H%M%S}.csv"
    out.write_text("lat,lon,name\n" + "\n".join(f"{a},{b},{n}" for a, b, n in pts), encoding="utf-8")
    return (f"{len(pts)} places match (saved in {_rel(out)}). " + ("Look at them all at once with satellite_sheet. " if pts else "None: loosen the query. ")
            + "First ones: " + "; ".join(f"{a},{b}" + (f" {n}" if n else "") for a, b, n in pts[:15]))


def satellite_sheet(points: str, zoom: int = 18) -> str:
    """A contact sheet of satellite views, one per place, numbered with their coordinates, to scan many candidate places quickly (like
    Bellingcat's tool). points: a .csv file from overpass_query, or "lat,lon; lat,lon; …". Up to 60 places per sheet. Satellite imagery: Esri."""
    import io
    import math
    import requests
    from PIL import Image, ImageDraw
    import agent
    if points.strip().endswith(".csv"):
        rows = _file(points.strip()).read_text(encoding="utf-8").splitlines()[1:]
        pts = [tuple(map(float, r.split(",")[:2])) for r in rows if r.strip()]
    else:
        pts = [tuple(map(float, p.split(",")[:2])) for p in points.replace("\n", ";").split(";") if "," in p]
    pts = pts[:60]
    if not pts:
        return "No places given."
    z, size, cols = max(12, min(int(zoom), 19)), 256, 6
    sheet = Image.new("RGB", (cols * size, math.ceil(len(pts) / cols) * (size + 22)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (la, lo) in enumerate(pts):
        n = 2 ** z
        x, y = int((lo + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n)
        try:
            tile = Image.open(io.BytesIO(requests.get(f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                                                      headers=UA, timeout=30).content)).convert("RGB")
        except Exception:
            tile = Image.new("RGB", (size, size), "#ddd")
        cx, cy = (i % cols) * size, (i // cols) * (size + 22)
        sheet.paste(tile, (cx, cy))
        draw.text((cx + 4, cy + size + 4), f"{i + 1}. {la:.5f},{lo:.5f}", fill="black")
    out = agent._work() / f"satellite-{datetime.datetime.now():%H%M%S}.jpg"
    sheet.save(out, quality=88)
    return (f"Sheet of {len(pts)} places: {_rel(out)} (imagery: Esri World Imagery). Look at it with look_at_image and give the user the numbers worth "
            "checking, with map_links. Today's imagery can hide things that older images show (a different season or light): check the best ones in Esri Wayback.")


def search_videos(query: str, max_results: int = 10) -> str:
    """Search YouTube for videos: the original, full-length source of a clip or a sound bite (a press conference, a speech, an interview),
    or other people's footage of the same event from other angles. Returns titles, channels, dates, lengths and links."""
    v._need(("yt-dlp", "yt_dlp"))
    import yt_dlp
    n = max(1, min(int(max_results), 25))
    with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "no_warnings": True}) as y:
        info = y.extract_info(f"ytsearch{n}:{query}", download=False)
    rows = []
    for e in info.get("entries") or []:
        dur = e.get("duration")
        rows.append(f"- {e.get('title')} · {e.get('channel') or e.get('uploader') or '?'}" + (f" · {int(dur // 60)}:{int(dur % 60):02d}" if dur else "")
                    + (f" · {e.get('upload_date')}" if e.get("upload_date") else "") + f" · https://www.youtube.com/watch?v={e.get('id')}")
    return "\n".join(rows) or "Nothing found."


TOOLS += [crop_detail, map_links, overpass_query, satellite_sheet, search_videos]
