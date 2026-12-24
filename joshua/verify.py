"""Checking a photo or a video the way a fact-checker does: is it generated or altered by AI, and is it what it claims to be.

The steps, in order (each one adds findings to the case; the verdict weighs them all):
  1. prepare      the best copy, its page (account, date, caption), keyframes, audio, the faces in it
  2. provenance   C2PA Content Credentials, metadata, generator traces
  3. watermarks   SynthID, OpenAI's and TikTok's checkers (online, only if you allow uploads)
  4. detectors    Deepfake-o-Meter and other detectors that look at the whole content (online, if allowed)
  5. faces        each face on its own: a single swapped face in a real video fools whole-frame detectors
  6. edits        brightness, contrast, saturation, enhancement: real photos that detectors call "AI"
  7. forensics    error levels, noise, copied areas: where an image was touched
  8. the world    first appearance, does the event exist, does the place exist, season, sun, weather, behaviour
  9. verdict      two judgements: the content (authentic … generated) and the claim (true … out of context)
A finding is a dict: step, title, text, weight ("fake", "real", "edit", "info", "error"), images (paths)."""
import datetime, hashlib, html, io, json, math, pathlib, re, shutil, subprocess, sys, time, urllib.parse, urllib.request
import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff", ".bmp", ".gif"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp"}
UA = {"User-Agent": "Joshua-verify/1.0 (local fact-checking assistant)"}


def _need(*pkgs):
    import subprocess as sp
    for pkg, mod in pkgs:
        try:
            __import__(mod)
        except ImportError:
            sp.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True, timeout=900)


def finding(step, title, text, weight="info", images=None, data=None):
    return {"step": step, "title": title, "text": text, "weight": weight, "images": [str(i) for i in images or []], "data": data or {}}


# ---------- 1. prepare ----------

def expand(source):
    """One link can hold several pictures and videos (a Telegram album). Returns [(address, what the post says)].
    Telegram's public embed page gives every item at full size, where the link preview gives only a small thumbnail."""
    src = str(source).strip()
    m = re.match(r"https?://t\.me/(?:s/)?([\w_]+)/(\d+)", src)
    if not m:
        return [(src, {})]
    raw = urllib.request.urlopen(urllib.request.Request(f"https://t.me/{m[1]}/{m[2]}?embed=1&mode=tme", headers=UA), timeout=30).read().decode("utf-8", "replace")
    items = re.findall(r"tgme_widget_message_photo_wrap[^>]*background-image:url\('([^']+)'\)", raw) + re.findall(r'<video[^>]+src="([^"]+)"', raw)
    text = re.search(r'tgme_widget_message_text[^>]*>(.*?)</div>', raw, re.S)
    when = re.search(r'<time[^>]+datetime="([^"]+)"', raw)
    page = {"url": src, "site": "Telegram", "account": m[1], "account_url": f"https://t.me/s/{m[1]}",
            "caption": html.unescape(re.sub(r"<[^>]+>", " ", text[1]))[:2000] if text else "", "posted": when[1][:10].replace("-", "") if when else None}
    return [(html.unescape(u), page) for u in dict.fromkeys(items)] or [(src, {})]


def acquire(source, folder):
    """The content into the case folder: a file you gave, or from a link (yt-dlp for social and video sites,
    a direct download for an image, otherwise the page's main picture or video). Also what the page says about it."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    page = {}
    src = str(source).strip()
    if not re.match(r"https?://", src):
        p = pathlib.Path(src)
        dest = folder / ("original" + p.suffix.lower())
        shutil.copy(p, dest)
        return dest, page
    # a direct image or video link
    ext = pathlib.Path(urllib.parse.urlparse(src).path).suffix.lower()
    if ext in IMAGE_EXT | VIDEO_EXT:
        dest = folder / ("original" + ext)
        req = urllib.request.Request(src, headers=UA)
        dest.write_bytes(urllib.request.urlopen(req, timeout=60).read())
        return dest, {"url": src}
    # a post or a video page: yt-dlp knows most sites and keeps the best quality
    _need(("yt-dlp", "yt_dlp"))
    import yt_dlp
    try:
        with yt_dlp.YoutubeDL({"outtmpl": str(folder / "original.%(ext)s"), "quiet": True, "no_warnings": True, "format": "bv*+ba/b", "merge_output_format": "mp4"}) as y:
            info = y.extract_info(src)
        files = sorted(folder.glob("original.*"))
        if files:
            page = {"url": src, "title": info.get("title"), "account": info.get("uploader") or info.get("channel"), "account_url": info.get("uploader_url") or info.get("channel_url"),
                    "posted": info.get("upload_date"), "caption": (info.get("description") or "")[:2000], "views": info.get("view_count"), "site": info.get("extractor_key"),
                    "tags": " ".join(info.get("tags") or [])}
            return files[0], page
    except Exception:
        pass
    # an article or a post yt-dlp doesn't know: its main picture (og:image) or video (og:video)
    req = urllib.request.Request(src, headers=UA)
    raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
    meta = lambda prop: (re.search(r'<meta[^>]+(?:property|name)=["\']' + prop + r'["\'][^>]+content=["\']([^"\']+)', raw) or [None, None])[1]
    media = meta("og:video") or meta("og:image")
    if not media:
        raise ValueError("no picture or video found at that address")
    media = urllib.parse.urljoin(src, html.unescape(media))
    ext = pathlib.Path(urllib.parse.urlparse(media).path).suffix.lower() or ".jpg"
    dest = folder / ("original" + ext)
    dest.write_bytes(urllib.request.urlopen(urllib.request.Request(media, headers=UA), timeout=60).read())
    page = {"url": src, "title": meta("og:title"), "caption": meta("og:description"), "site": meta("og:site_name"), "posted": meta("article:published_time")}
    return dest, page


def kind(path):
    return "video" if pathlib.Path(path).suffix.lower() in VIDEO_EXT else "image"


def keyframes(video, folder, most=12):
    """One frame for each change of scene (where the picture changes most), plus the first; at most 'most'."""
    _need(("av", "av"))
    import av
    folder = pathlib.Path(folder)
    with av.open(str(video)) as c:
        stream = c.streams.video[0]
        fps = float(stream.average_rate or 25)
        step = max(1, int(fps / 4))  # four frames a second are enough to see cuts
        prev, scored = None, []
        for i, frame in enumerate(c.decode(stream)):
            if i % step:
                continue
            small = np.asarray(frame.to_image().convert("L").resize((64, 36)), dtype=np.float32)
            change = 255.0 if prev is None else float(np.abs(small - prev).mean())
            scored.append((change, frame.time or i / fps, frame.to_image()))
            prev = small
            if len(scored) > 4 * 60 * 10:  # the first ten minutes
                break
    first = scored[0]
    best = sorted(scored[1:], key=lambda s: -s[0])[: most - 1]
    chosen = sorted([first] + best, key=lambda s: s[1])
    out = []
    for change, t, img in chosen:
        p = folder / f"frame-{t:07.2f}s.jpg"
        img.save(p, quality=95)
        out.append((t, p))
    return out


def audio_track(video, folder):
    """The sound, as a file for the transcription and the audio checks; None if the video has no sound."""
    _need(("av", "av"))
    import av
    out = pathlib.Path(folder) / "audio.wav"
    with av.open(str(video)) as c:
        if not c.streams.audio:
            return None
    try:
        import transcribe  # its own way of reading audio from any file
        return pathlib.Path(video)
    except Exception:
        return None


# ---------- 2. provenance ----------

AI_SOURCE = ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia", "compositeSynthetic")  # algorithmicMedia alone is computer-drawn without AI training
GENERATORS = re.compile(r"\b(midjourney|dall[·\-\s]?e|stable[ _-]?diffusion|firefly|imagen|gemini|chatgpt|openai|sora|veo|runway|kling|pika|flux|ideogram|leonardo\.ai|nightcafe|comfyui|automatic1111|novelai|grok|aurora|seedream|hailuo|luma)\b", re.I)


def c2pa_check(path):
    """Content Credentials: who signed the file, with which tool, and what was done to it. A file made by AI says so here,
    and so does one whose colours were only adjusted."""
    _need(("c2pa-python", "c2pa"))
    import c2pa
    try:
        j = json.loads(c2pa.Reader(str(path)).json())
    except Exception as e:
        if "NotFound" in type(e).__name__ or "no JUMBF" in str(e) or "ManifestNotFound" in str(e):
            return finding("provenance", "Content Credentials (C2PA)", "None in the file. Most photos and videos have none, and copies made by apps or social networks usually lose them: this says nothing either way.")
        return finding("provenance", "Content Credentials (C2PA)", f"Couldn't read them: {e}", "error")
    m = j["manifests"][j["active_manifest"]]
    tool = m.get("claim_generator") or ", ".join(g.get("name", "") for g in m.get("claim_generator_info", []) if isinstance(g, dict))
    signer = (m.get("signature_info") or {}).get("issuer", "?")
    actions, sources = [], []
    for a in m.get("assertions", []):
        if "actions" in a.get("label", ""):
            for x in a.get("data", {}).get("actions", []):
                actions.append(x.get("action", "").replace("c2pa.", ""))
                src = x.get("digitalSourceType", "")
                if src:
                    sources.append(src.rsplit("/", 1)[-1])
    ai = [s for s in sources if s in AI_SOURCE]
    valid = j.get("validation_state", "?")
    text = (f"Signed by: {signer}. Made with: {tool or '?'}. What was done: {', '.join(dict.fromkeys(actions)) or 'not said'}. "
            + (f"Source type: {', '.join(dict.fromkeys(sources))}. " if sources else "") + f"Signature check: {valid}.")
    if ai:
        return finding("provenance", "Content Credentials (C2PA)", text + " The credentials say AI made it or part of it.", "fake", data={"ai": ai, "tool": tool})
    if actions and all(a in ("color_adjustments", "cropped", "resized", "edited", "filtered", "opened", "placed", "published", "transcoded", "repackaged") for a in actions):
        return finding("provenance", "Content Credentials (C2PA)", text + " Only ordinary edits are declared.", "edit", data={"tool": tool})
    return finding("provenance", "Content Credentials (C2PA)", text, "real" if "created" in actions else "info", data={"tool": tool})


def metadata_check(path, page=None):
    """What the file says about itself: camera, software, dates, place, and the traces some generators leave."""
    p = pathlib.Path(path)
    out, flags = {}, []
    if kind(p) == "image":
        try:
            im = Image.open(p)
            ex = im.getexif()
            names = {271: "camera maker", 272: "camera", 305: "software", 306: "date", 315: "author"}
            for k, n in names.items():
                if ex.get(k):
                    out[n] = str(ex.get(k)).strip()
            sub = ex.get_ifd(0x8769)
            if sub.get(36867):
                out["taken"] = str(sub.get(36867))
            gps = ex.get_ifd(0x8825)
            if gps.get(2) and gps.get(4):
                dms = lambda v, ref: (float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600) * (-1 if ref in ("S", "W") else 1)
                out["gps"] = f"{dms(gps[2], gps.get(1, 'N')):.5f}, {dms(gps[4], gps.get(3, 'E')):.5f}"
            for k, v in (im.info or {}).items():  # PNG text: Stable Diffusion and ComfyUI write their settings here
                if isinstance(v, str) and k.lower() in ("parameters", "prompt", "workflow", "comment", "description", "software", "source", "ai_metadata"):
                    out[f"png {k}"] = v[:300]
            xmp = im.info.get("xmp") or (im.getxmp() if hasattr(im, "getxmp") else None)
            if xmp:
                raw = xmp.decode("utf-8", "replace") if isinstance(xmp, bytes) else json.dumps(xmp)[:20000]
                for s in AI_SOURCE:
                    if s in raw:
                        flags.append(f"XMP declares DigitalSourceType {s}")
                if GENERATORS.search(raw):
                    flags.append("XMP mentions " + GENERATORS.search(raw).group(0))
        except Exception as e:
            return finding("provenance", "File metadata", f"Couldn't read it: {e}", "error")
    else:
        _need(("av", "av"))
        import av
        with av.open(str(p)) as c:
            out.update({k: v for k, v in (c.metadata or {}).items() if k in ("encoder", "creation_time", "com.apple.quicktime.make", "com.apple.quicktime.model", "com.apple.quicktime.software",
                                                                           "com.apple.quicktime.location.ISO6709", "com.android.version", "location", "major_brand", "comment", "title")})
            v = c.streams.video[0]
            out["video"] = f"{v.codec_context.name} {v.width}×{v.height}, {float(v.average_rate or 0):.0f} fps, {float(c.duration or 0) / 1e6:.0f} s"
    blob = " ".join(map(str, out.values()))
    if GENERATORS.search(blob):
        flags.append("the metadata names " + GENERATORS.search(blob).group(0))
    if any(k.startswith("png ") and ("Steps:" in out[k] or "Sampler" in out[k] or "{" in out[k]) for k in out):
        flags.append("the image carries a generator's settings (prompt, steps, sampler)")
    lines = "; ".join(f"{k}: {v}" for k, v in out.items()) or "none (normal for images saved by apps and social networks)"
    camera = out.get("camera") or out.get("com.apple.quicktime.model")
    if flags:
        return finding("provenance", "File metadata", f"{lines}. Traces of a generator: {'; '.join(flags)}.", "fake", data=out)
    return finding("provenance", "File metadata", lines + (f". A camera is named ({camera}): easy to fake, but generators don't usually write one." if camera else "."), "real" if camera else "info", data=out)


# ---------- 6. edits that aren't fakes ----------

def global_edits(image_path):
    """Signs that the whole picture was adjusted (brightness, contrast, saturation, sharpening, upscaling, 'AI enhance').
    They change every pixel the same way: detectors may call the result AI, though nothing was invented."""
    im = Image.open(image_path).convert("RGB")
    a = np.asarray(im, dtype=np.float32)
    gray = a.mean(axis=2)
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32)
    sat = hsv[..., 1].mean() / 255
    clip_hi = float((gray >= 254).mean())
    clip_lo = float((gray <= 1).mean())
    hist = np.bincount(gray.astype(np.uint8).ravel(), minlength=256)
    inner = hist[10:246]
    gaps = int(((inner == 0) & (np.convolve(inner > 0, [1, 0, 1], "same") == 2)).sum())  # empty levels between full ones: a stretched histogram
    lap = np.asarray(im.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    sharp = float(lap.var())
    signs = []
    if sat > 0.65:
        signs.append(f"very saturated colours ({sat:.0%} average saturation)")
    if clip_hi > 0.02 or clip_lo > 0.02:
        signs.append(f"clipped {'highlights' if clip_hi > clip_lo else 'shadows'} ({max(clip_hi, clip_lo):.1%} of the picture)")
    if gaps > 12:
        signs.append(f"a stretched histogram ({gaps} empty levels: contrast or brightness raised)")
    if sharp > 2500:
        signs.append("strong sharpening")
    text = ("Signs of adjustments to the whole picture: " + "; ".join(signs) + ". Adjustments like these can make detectors say \"AI\" although nothing was invented: "
            "if detectors disagree, or see AI with no local anomaly, this is the likely reason.") if signs else "No sign of strong adjustments to the whole picture."
    return finding("edits", "Brightness, contrast, saturation", text, "edit" if signs else "info", data={"saturation": round(sat, 3), "clipped": round(max(clip_hi, clip_lo), 4), "gaps": gaps, "sharpness": round(sharp)})


def normalised(image_path, out):
    """The picture with its global adjustments softened (saturation, contrast): if a detector's "AI" score drops on
    this copy, the score came from the adjustments, not from something invented."""
    im = Image.open(image_path).convert("RGB")
    from PIL import ImageEnhance
    im = ImageEnhance.Color(im).enhance(0.75)
    im = ImageEnhance.Contrast(im).enhance(0.85)
    im = im.filter(ImageFilter.GaussianBlur(0.4))
    im.save(out, quality=92)
    return out


# ---------- 7. forensics ----------

def ela(image_path, out, quality=90):
    """Error level analysis: save the image again as JPEG and look at what changes. Areas pasted in or retouched often
    react differently from the rest. Bright, sharp-edged islands are the thing to look at; edges and text are always bright."""
    im = Image.open(image_path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    diff = np.asarray(ImageChops.difference(im, Image.open(buf)), dtype=np.float32).max(axis=2)
    scale = 255.0 / max(1.0, np.percentile(diff, 99.5))
    vis = Image.fromarray(np.clip(diff * scale, 0, 255).astype(np.uint8)).convert("L")
    ImageOps.autocontrast(vis).convert("RGB").save(out, quality=92)
    # blocks whose error level stands out from the picture's own: possible islands
    h, w = diff.shape
    b = 32
    blocks = diff[: h - h % b, : w - w % b].reshape(h // b, b, w // b, b).mean(axis=(1, 3))
    z = (blocks - np.median(blocks)) / (np.std(blocks) + 1e-6)
    share = float((z > 3).mean())
    return finding("forensics", "Error level analysis", ("Some areas react very differently from the rest when the picture is saved again: look at the bright islands in the map. "
                                                        "They can be pasted or retouched areas; they can also be just very detailed parts.") if share > 0.02 else
                   "The picture reacts evenly when saved again: no area stands out.", "fake" if share > 0.06 else "info", [out], {"outliers": round(share, 3)})


def noise_map(image_path, out):
    """The fine grain of the picture (noise), area by area. A camera's noise is the same everywhere; a pasted or generated
    area often has a different grain, smoother or rougher."""
    g = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
    resid = g - np.asarray(Image.fromarray(g.astype(np.uint8)).filter(ImageFilter.MedianFilter(3)), dtype=np.float32)
    h, w = resid.shape
    b = 32
    blocks = resid[: h - h % b, : w - w % b].reshape(h // b, b, w // b, b).std(axis=(1, 3))
    norm = blocks / (np.percentile(blocks, 99) + 1e-6)
    Image.fromarray(np.clip(norm * 255, 0, 255).astype(np.uint8)).resize((w - w % b, h - h % b), Image.NEAREST).convert("RGB").save(out, quality=92)
    flat = blocks[blocks > 0]
    spread = float(np.std(np.log(flat + 1e-3))) if flat.size else 0.0
    smooth = float((blocks < 0.25 * np.median(blocks)).mean())
    text = (f"The grain varies a lot between areas (spread {spread:.2f}), with {smooth:.0%} of very smooth areas. Generated pictures and pasted areas are often too smooth; "
            "skies, walls and out-of-focus backgrounds are smooth in real photos too." if smooth > 0.15 else f"The grain is fairly even across the picture (spread {spread:.2f}).")
    return finding("forensics", "Noise", text, "fake" if smooth > 0.35 else "info", [out], {"spread": round(spread, 2), "smooth": round(smooth, 3)})


def copy_move(image_path, out):
    """Areas copied from one part of the picture to another (to hide or duplicate something): the same small patterns
    found twice, at the same distance from each other."""
    _need(("opencv-python-headless", "cv2"))
    import cv2
    img = cv2.imread(str(image_path))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(0, contrastThreshold=0.01)
    kp, des = sift.detectAndCompute(g, None)
    if des is None or len(kp) < 20:
        return finding("forensics", "Copied areas", "Too little detail to search for copied areas.")
    pairs = []
    for m in cv2.BFMatcher(cv2.NORM_L2).knnMatch(des, des, k=4):
        others = [x for x in m if math.dist(kp[x.queryIdx].pt, kp[x.trainIdx].pt) > 20]  # not the point itself
        if others and (len(others) < 2 or others[0].distance < 0.6 * others[1].distance):  # clearly more alike than anything else
            pairs.append((kp[others[0].queryIdx].pt, kp[others[0].trainIdx].pt))
    shifts = {}
    for a, b in pairs:  # copied areas move many points by the same shift
        key = (round((b[0] - a[0]) / 10), round((b[1] - a[1]) / 10))
        if key[0] < 0 or (key[0] == 0 and key[1] < 0):  # the same copy seen from the other end
            key, a, b = (-key[0], -key[1]), b, a
        shifts.setdefault(key, []).append((a, b))
    groups = [v for v in shifts.values() if len(v) >= 8]
    if not groups:
        return finding("forensics", "Copied areas", "No area appears copied elsewhere in the picture.")
    for grp in groups:
        for a, b in grp:
            cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (0, 0, 255), 1)
    cv2.imwrite(str(out), img)
    return finding("forensics", "Copied areas", f"{len(groups)} group(s) of identical details moved by the same distance: an area may have been copied to cover or repeat something. "
                   "Repeating patterns (tiles, windows, fences) cause this too, and often do in city pictures: look at the lines before concluding.", "info", [out], {"groups": len(groups)})


# ---------- 5. faces, one by one ----------

def _face_model():
    """OpenCV's YuNet face finder (230 KB), downloaded once from OpenCV's own model zoo."""
    f = pathlib.Path(__file__).parent / "verify-models" / "face_detection_yunet_2023mar.onnx"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        url = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        f.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read())
    return f

def faces(media, folder, frames=None):
    """Every face, as a strip of crops over time (for a video) or one crop (for a photo), with simple measures of how it
    fits the rest of the picture. A single swapped face in a real video is averaged away by whole-frame detectors:
    here each face is looked at on its own."""
    _need(("opencv-python-headless", "cv2"))
    import cv2
    folder = pathlib.Path(folder)
    finder = cv2.FaceDetectorYN.create(str(_face_model()), "", (320, 320), 0.8)

    def detect(img):
        finder.setInputSize((img.shape[1], img.shape[0]))
        _, got = finder.detect(img)
        side = max(40, min(img.shape[:2]) // 20)
        return [tuple(int(a) for a in r[:4]) for r in (got if got is not None else []) if r[2] >= side and r[3] >= side]
    shots = []  # (time, image as numpy BGR)
    if kind(media) == "image":
        shots = [(0.0, cv2.imread(str(media)))]
    else:
        import av
        with av.open(str(media)) as c:
            s = c.streams.video[0]
            total = float(c.duration or 0) / 1e6 or 10
            want = set(round(total * i / 40, 1) for i in range(40))
            for f in c.decode(s):
                t = round(f.time or 0, 1)
                if t in want:
                    want.discard(t)
                    shots.append((t, cv2.cvtColor(np.asarray(f.to_image()), cv2.COLOR_RGB2BGR)))
                if not want or (f.time or 0) > 600:
                    break
    tracks = []  # each: list of (time, box, crop)
    for t, img in shots:
        for (x, y, w, h) in detect(img):
            x, y = max(0, x), max(0, y)
            box = (x, y, w, h)
            best = None
            for tr in (tracks if t or len(shots) > 1 else []):  # the same face if it's near where that face was last (a photo: each face is its own)
                px, py, pw, ph = tr[-1][1]
                if abs((x + w / 2) - (px + pw / 2)) < max(w, pw) and abs((y + h / 2) - (py + ph / 2)) < max(h, ph):
                    best = tr
                    break
            pad = int(0.25 * w)
            crop = img[max(0, y - pad): y + h + pad, max(0, x - pad): x + w + pad]
            (best.append if best is not None else (lambda item: tracks.append([item])))((t, box, crop, img))
    out = []
    for n, tr in enumerate(sorted(tracks, key=len, reverse=True)[:4], 1):
        if kind(media) == "video" and len(tr) < 3:
            continue
        crops = [cv2.resize(c, (160, 160)) for _, _, c, _ in tr[:: max(1, len(tr) // 8)][:8]]
        strip = folder / f"face-{n}.jpg"
        cv2.imwrite(str(strip), np.hstack(crops))
        # how sharp the face is compared with what's around it: a pasted face is often blurrier or sharper than its surroundings
        ratios, colour = [], []
        for _, (x, y, w, h), _, img in tr:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            inner = g[y + h // 6: y + h - h // 6, x + w // 6: x + w - w // 6]
            ring = g[max(0, y - h // 3): y + h + h // 3, max(0, x - w // 3): x + w + w // 3]
            sharp = lambda a: float(cv2.Laplacian(a, cv2.CV_32F).var()) + 1e-3
            ratios.append(sharp(inner) / sharp(ring))
            colour.append(img[y: y + h, x: x + w].reshape(-1, 3).mean(axis=0))
        r = float(np.median(ratios))
        flicker = float(np.std([c.mean() for c in colour]) / (np.mean([c.mean() for c in colour]) + 1e-3)) if len(colour) > 2 else 0.0
        odd = r < 0.35 or r > 2.5 or flicker > 0.08
        out.append(finding("faces", f"Face {n}", (f"Seen in {len(tr)} of {len(shots)} frames. " if kind(media) == "video" else "")
                           + f"Sharpness compared with its surroundings: {r:.2f} (about 1 is normal)"
                           + (f"; brightness changes from frame to frame: {flicker:.0%}" if kind(media) == "video" else "")
                           + (". The face doesn't match its surroundings the way a filmed face does: a reason to look closely at it." if odd else "."),
                           "fake" if odd else "info", [strip], {"sharpness_ratio": round(r, 2), "flicker": round(flicker, 3), "frames": len(tr)}))
    if not out:
        out.append(finding("faces", "Faces", "No face clear enough to examine on its own."))
    return out


# ---------- what the vision model sees ----------

LOOK = {"type": "object", "properties": {
    "anomalies": {"type": "array", "items": {"type": "object", "properties": {"what": {"type": "string"}, "where": {"type": "string"}, "how_sure": {"type": "string", "enum": ["clear", "possible"]}}, "required": ["what", "how_sure"]}},
    "place_clues": {"type": "array", "items": {"type": "string"}},
    "likely_places": {"type": "array", "items": {"type": "string"}},
    "season_clues": {"type": "array", "items": {"type": "string"}},
    "time_of_day": {"type": "string"},
    "behaviour": {"type": "string"},
    "too_perfect": {"type": "string"},
    "makes_sense": {"type": "string"},
    "point_of_view": {"type": "string"},
    "text_seen": {"type": "array", "items": {"type": "string"}}},
    "required": ["anomalies", "place_clues", "likely_places", "season_clues", "time_of_day", "behaviour", "too_perfect", "makes_sense", "point_of_view", "text_seen"]}

LOOK_PROMPT = """You are a fact-checker examining {what}. Look closely and report only what you can see.
1. anomalies: signs that it was generated or altered by AI or edited: hands and fingers, teeth, ears, eyes and gaze, hair edges, glasses,
   text that is garbled or not a real language, signs and logos, shadows that disagree with the light, reflections, repeated or melted textures,
   objects that merge, impossible geometry, a face that doesn't match its neck or skin or the light around it.
2. place_clues: what tells where this is: language of signs and shops, licence plates, road markings, which side cars drive, architecture,
   street furniture, vegetation, landscape, landmarks, uniforms and insignia. likely_places: your best guesses, most likely first.
3. season_clues: leaves on trees or not, blossom, snow, people's clothes, light. time_of_day: from light and shadows.
4. behaviour: what people (and animals, vehicles) do, and whether it fits what is happening: for example an explosion and nobody runs or looks,
   a crowd that moves oddly, people who don't react to what should frighten or surprise them. Say "nothing odd" if so.
5. too_perfect: is it "too perfect" for a real event: cinematic framing, ideal light, everything happening in frame at the right moment, a camera
   that was ready before anything happened, no motion blur where there should be? Say what, or "no".
6. makes_sense: does anything not make sense: scale, physics, a vehicle with no driver, smoke blowing two ways, an object that changes between frames? Say what, or "nothing".
7. point_of_view: where must the camera have been, and is that possible: a phone at street level, a balcony, a drone, a helicopter?
   Is it plausible that someone was there, filming, at that moment?
8. text_seen: any readable text, exactly as written.
{claim}"""


def look(llm, images, what, claim="", small=False):
    """The vision model's own examination of the picture (or of a video's keyframes)."""
    got = llm.json(LOOK_PROMPT.format(what=what, claim=f"The content is said to show: {claim}. Note anything that contradicts that." if claim else ""), LOOK, images)
    clear = [a for a in got.get("anomalies", []) if a.get("how_sure") == "clear"]
    possible = [a for a in got.get("anomalies", []) if a.get("how_sure") != "clear"]
    txt = ("Clear anomalies: " + "; ".join(f"{a['what']}" + (f" ({a['where']})" if a.get("where") else "") for a in clear) + ". " if clear else "No clear anomaly. ") + \
          ("Possible ones: " + "; ".join(a["what"] for a in possible) + ". " if possible else "")
    if small and clear:
        txt += "On a picture this small, these may be compression, not generation."
    # a test on 30 settled cases: the vision model reported "clear anomalies" on 14 of 15 real photos, as often as on AI images, so they are leads, not evidence
    findings = [finding("look", "Visual inconsistencies", txt + "Impressions of the vision model: worth a look, not evidence on their own.", "info", data=got)]
    plain = lambda v: not v or re.match(r"^\s*(no|none|nothing|normal|fits|plausible|possible|yes, plausible)\b", v, re.I)
    for key, title in (("behaviour", "Do people behave as they would?"), ("too_perfect", "Too perfect an event?"), ("makes_sense", "Does anything not make sense?"),
                       ("point_of_view", "Is the point of view possible?")):
        v = got.get(key, "")
        # the point of view was flagged as often on real photos as on AI ones in the test: shown, but never counted as a sign of fake
        odd = key != "point_of_view" and not plain(v) and not (key == "behaviour" and re.search(r"nothing odd|no unusual|react(s)? (normally|as expected)", v, re.I)) and not (key == "point_of_view" and re.search(r"\b(plausible|possible|likely)\b", v, re.I) and not re.search(r"\b(implausible|impossible|unlikely)\b", v, re.I))
        findings.append(finding("questions", title, v or "Nothing to note.", "fake" if odd else "info"))
    return findings, got


# ---------- AI admitted, and the account's record ----------

ADMITTED = re.compile(r"(#ai\b|#aiart|#aigenerated|#aivideo|#sora|#veo|#midjourney|ai[- ]generated|generated (with|by) ai|made (with|by|using) ai|created (with|by|using) ai|\bai video\b|\bai art\b|"
                      r"synthetic|deepfake|not real|parody|satire|fatto con l'?ia|generato (con|dall'?)\s*ia|creato con l'?ia|\bia\b generat|cgi|vfx|3d render|altered or synthetic|contains ai)", re.I)


def admitted(page):
    """Does the post itself say it's AI? The caption, title and tags, and the platform's own AI labels."""
    blob = " ".join(str(page.get(k) or "") for k in ("title", "caption", "tags", "labels"))
    m = ADMITTED.search(blob) or GENERATORS.search(blob)
    if m:
        i = m.start()
        return finding("admitted", "AI admitted", f"The post itself says so: \"…{blob[max(0, i - 80): i + 80].strip()}…\"", "fake", data={"match": m.group(0)})
    return finding("admitted", "AI admitted", "The caption and title don't say AI was used." if blob.strip() else "No caption or title to read (a file, not a post).")


def track_record(page, search):
    """The account's history: other posts that are AI or were called fake. An account that posts AI content often is a strong clue."""
    acct, url = page.get("account"), page.get("account_url")
    out = []
    if url:
        try:
            _need(("yt-dlp", "yt_dlp"))
            import yt_dlp
            with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "playlistend": 30, "no_warnings": True}) as y:
                info = y.extract_info(url, download=False)
            titles = [e.get("title") or "" for e in (info.get("entries") or [])][:30]
            ai = [x for x in titles if ADMITTED.search(x) or GENERATORS.search(x)]
            if titles:
                out.append(finding("record", "The account's other posts", f"{len(ai)} of its last {len(titles)} posts say they're AI" + (": " + "; ".join(ai[:4]) if ai else "") + ".",
                                   "fake" if len(ai) >= 3 else "info", data={"ai_posts": len(ai), "posts": len(titles)}))
        except Exception:
            pass
    if acct:
        found = search(f"\"{acct}\" AI generated OR fake OR deepfake")
        out.append(finding("record", "What others say about the account", found[:1500] if found else "Nothing found.", "info"))
    return out


# ---------- 8. the world: place, date, season, sun, weather, event, first appearance ----------

CLAIM = {"type": "object", "properties": {"event": {"type": "string"}, "place": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD, or empty"},
                                          "time": {"type": "string", "description": "HH:MM local, or empty"}, "people": {"type": "array", "items": {"type": "string"}}},
         "required": ["event", "place", "date", "time", "people"]}


MONTHS = {m: n for n, names in enumerate([("january", "gennaio", "janvier", "januar", "enero", "jan"), ("february", "febbraio", "février", "februar", "febrero", "feb"),
            ("march", "marzo", "mars", "märz", "mar"), ("april", "aprile", "avril", "abril", "apr"), ("may", "maggio", "mai", "mayo"), ("june", "giugno", "juin", "juni", "junio", "jun"),
            ("july", "luglio", "juillet", "juli", "julio", "jul"), ("august", "agosto", "août", "aug"), ("september", "settembre", "septembre", "septiembre", "sep", "sept"),
            ("october", "ottobre", "octobre", "oktober", "octubre", "oct"), ("november", "novembre", "noviembre", "nov"), ("december", "dicembre", "décembre", "dezember", "diciembre", "dec")], 1) for m in names}


def iso_day(text):
    """'8 January 2025', 'January 8, 2025', '2025-01-08' or 'the evening of 6 gennaio 2021' as 2025-01-08; '' when there is no full date.
    In the test the model wrote dates as in the claim, so the weather and sun checks never ran."""
    text = (text or "").lower()
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-zéûä]+)\.?,?\s+(\d{4})", text) or re.search(r"([a-zéûä]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", text)
        if not m:
            return ""
        a, b, y = m.groups()
        d, month = (a, b) if a.isdigit() else (b, a)
        if month not in MONTHS:
            return ""
        y, mo, d = int(y), MONTHS[month], int(d)
    try:
        return datetime.date(y, mo, d).isoformat()
    except ValueError:
        return ""


def read_claim(llm, claim):
    if not claim.strip():
        return {}
    got = llm.json(f"Extract from this claim about a photo or video what it says happened, where, when and who appears. Leave empty what it doesn't say.\nClaim: {claim}", CLAIM)
    got["date"] = iso_day(got.get("date", "")) or iso_day(claim)
    return got


def geocode(place):
    """A place name to coordinates, with OpenStreetMap's own search (Nominatim)."""
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode({"q": place, "format": "json", "limit": 1})
    got = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20).read())
    return (float(got[0]["lat"]), float(got[0]["lon"]), got[0]["display_name"]) if got else None


def weather(lat, lon, day):
    """The weather on that day at that place, from Open-Meteo's archive (free, no account)."""
    q = {"latitude": lat, "longitude": lon, "start_date": day, "end_date": day, "timezone": "auto",
         "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum,cloud_cover_mean,sunrise,sunset"}
    recent = (datetime.date.today() - datetime.date.fromisoformat(day)).days < 7
    base = "https://api.open-meteo.com/v1/forecast?" if recent else "https://archive-api.open-meteo.com/v1/archive?"
    if recent:  # the archive is a few days behind: recent days come from the forecast service
        q.pop("start_date"), q.pop("end_date")
        q["past_days"] = 10
    d = json.loads(urllib.request.urlopen(urllib.request.Request(base + urllib.parse.urlencode(q), headers=UA), timeout=30).read())["daily"]
    i = d["time"].index(day) if day in d["time"] else 0
    codes = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "fog", 51: "drizzle", 53: "drizzle", 55: "drizzle", 61: "rain", 63: "rain", 65: "heavy rain",
             71: "snow", 73: "snow", 75: "heavy snow", 80: "showers", 81: "showers", 82: "heavy showers", 95: "thunderstorm", 96: "thunderstorm", 99: "thunderstorm"}
    return {"sky": codes.get(d["weather_code"][i], f"code {d['weather_code'][i]}"), "max": d["temperature_2m_max"][i], "min": d["temperature_2m_min"][i], "rain_mm": d["precipitation_sum"][i],
            "snow_cm": d["snowfall_sum"][i], "clouds": d["cloud_cover_mean"][i], "sunrise": d["sunrise"][i][-5:], "sunset": d["sunset"][i][-5:]}


def sun(lat, lon, when_utc):
    """The sun's height above the horizon and its direction (degrees from north), at a place and a moment (UTC)."""
    d = when_utc
    n = (d - datetime.datetime(2000, 1, 1, 12, tzinfo=datetime.timezone.utc)).total_seconds() / 86400
    L = math.radians((280.46 + 0.9856474 * n) % 360)
    g = math.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + math.radians(1.915) * math.sin(g) + math.radians(0.02) * math.sin(2 * g)
    eps = math.radians(23.439 - 0.0000004 * n)
    ra, dec = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam)), math.asin(math.sin(eps) * math.sin(lam))
    gmst = (18.697374558 + 24.06570982441908 * n) % 24
    ha = math.radians(gmst * 15 + lon) - ra
    la = math.radians(lat)
    alt = math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha))
    az = math.atan2(-math.sin(ha), math.tan(dec) * math.cos(la) - math.sin(la) * math.cos(ha))
    return round(math.degrees(alt), 1), round(math.degrees(az) % 360)


def place_links(la, lo):
    return {"Google Street View": f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={la},{lo}",
            "Google Maps (satellite)": f"https://www.google.com/maps/@{la},{lo},18z/data=!3m1!1e3",
            "Google Earth (3D)": f"https://earth.google.com/web/@{la},{lo},300a,800d,35y,0h,60t,0r",
            "Apple Maps": f"https://maps.apple.com/?ll={la},{lo}&t=k&z=18",
            "Mapillary (street photos)": f"https://www.mapillary.com/app/?lat={la}&lng={lo}&z=17",
            "Esri Wayback (old satellite images)": f"https://livingatlas.arcgis.com/wayback/#mapCenter={lo}%2C{la}%2C18"}


DETAILS = {"type": "object", "properties": {"details": {"type": "array", "items": {"type": "object", "properties": {
    "what": {"type": "string"}, "left": {"type": "number"}, "top": {"type": "number"}, "right": {"type": "number"}, "bottom": {"type": "number"}},
    "required": ["what", "left", "top", "right", "bottom"]}}}, "required": ["details"]}


def details(llm, image, folder):
    """The searchable details of a picture (a tower, a shop sign, a logo, a street name, a plate), each cut out and enlarged: searched on
    their own, they find a place that the whole picture doesn't (the method of YLE's and SVT's verification teams)."""
    from PIL import Image
    got = llm.json("Find up to 3 small details in this picture that could reveal where it was taken if searched on their own: a distinctive "
                   "building or tower, a shop name or a social media link on a window, a street name or road sign, a logo, a number plate, a "
                   "monument. For each, say what it is and give its box as fractions of the width and height (0 to 1). None: an empty list.",
                   DETAILS, [image])
    img = Image.open(image).convert("RGB")
    w, h = img.size
    out = []
    for n, d in enumerate(got.get("details", [])[:3], 1):
        try:
            box = [max(0.0, min(1.0, float(d[k]))) for k in ("left", "top", "right", "bottom")]
            if box[2] - box[0] < 0.02 or box[3] - box[1] < 0.02:
                continue
            crop = img.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
            if min(crop.size) < 500:
                k = 500 / min(crop.size)
                crop = crop.resize((int(crop.width * k), int(crop.height * k)), Image.LANCZOS)
            f = pathlib.Path(folder) / f"detail-{n}.jpg"
            crop.save(f, quality=92)
            out.append((d.get("what", ""), f))
        except Exception:
            continue
    return out


def world(llm, claim, parsed, seen, page, search):
    """Does the world agree with the claim: the place, the season and weather, the sun, the event, the posting date."""
    out = []
    place = parsed.get("place", "")
    day = parsed.get("date", "")
    where = None
    if place:
        try:
            where = geocode(place)
        except Exception as e:
            out.append(finding("world", "Place", f"Couldn't look up {place}: {e}", "error"))
    if where:
        lat, lon, name = where
        judged = llm.json(f"The content is said to be from: {name}. A vision model saw these clues in it: {json.dumps(seen.get('place_clues', []), ensure_ascii=False)}; "
                          f"its guesses: {json.dumps(seen.get('likely_places', []), ensure_ascii=False)}; text seen: {json.dumps(seen.get('text_seen', []), ensure_ascii=False)}. "
                          "Do the clues fit that place, contradict it, or say nothing either way? Be concrete (language, plates, driving side, architecture, landscape).",
                          {"type": "object", "properties": {"fits": {"type": "string", "enum": ["fits", "contradicts", "unclear"]}, "why": {"type": "string"}}, "required": ["fits", "why"]})
        out.append(finding("world", "Does the place match?", f"Claimed: {name}. {judged.get('why', '')}", {"fits": "real", "contradicts": "fake"}.get(judged.get("fits"), "info"), data={"lat": lat, "lon": lon}))
        out.append(finding("geo", "See the place", "Compare the picture with the place from every side: Street View, satellite, 3D, and older satellite images "
                           "(another season or light can show what today's image hides).", data={"links": place_links(lat, lon)}))
    if where and re.match(r"\d{4}-\d{2}-\d{2}$", day or ""):
        lat, lon, name = where
        try:
            w = weather(lat, lon, day)
            facts = f"On {day} at {name.split(',')[0]}: {w['sky']}, {w['min']}–{w['max']} °C, rain {w['rain_mm']} mm, snow {w['snow_cm']} cm, sunrise {w['sunrise']}, sunset {w['sunset']}."
            if parsed.get("time"):
                hh, mm = map(int, parsed["time"].split(":")[:2])
                local = datetime.datetime.fromisoformat(f"{day}T{hh:02d}:{mm:02d}")
                guess_utc = (local - datetime.timedelta(hours=round(lon / 15))).replace(tzinfo=datetime.timezone.utc)
                alt, az = sun(lat, lon, guess_utc)
                facts += f" At {parsed['time']} the sun was {alt}° above the horizon, toward {az}° (0 = north): shadows point the opposite way, " + ("long" if 0 < alt < 25 else "short" if alt > 50 else "medium") + "." if alt > 0 else f" At {parsed['time']} the sun was below the horizon: it was dark."
            judged = llm.json(f"{facts}\nIn the content, season clues: {json.dumps(seen.get('season_clues', []), ensure_ascii=False)}; time of day: {seen.get('time_of_day', '')}. "
                              "Do the season, weather, light and time of day in the content fit these facts? Consider the hemisphere and the climate.",
                              {"type": "object", "properties": {"fits": {"type": "string", "enum": ["fits", "contradicts", "unclear"]}, "why": {"type": "string"}}, "required": ["fits", "why"]})
            out.append(finding("world", "Season, weather, sun", facts + " " + judged.get("why", ""), {"fits": "real", "contradicts": "fake"}.get(judged.get("fits"), "info"), data=w))
        except Exception as e:
            out.append(finding("world", "Season, weather, sun", f"Couldn't check the weather: {e}", "error"))
    if parsed.get("event"):
        q = f"{parsed['event']} {place} {day}".strip()
        news = search(q)
        checks = search(f"{parsed['event']} {place} fact check")
        judged = llm.json(f"Claim: {claim}\nNews search results:\n{news[:4000]}\n\nFact-check search results:\n{checks[:3000]}\n\n"
                          "1) Did this event happen, according to reliable sources? 2) Has someone already fact-checked this content or this claim? Name sources.",
                          {"type": "object", "properties": {"event": {"type": "string", "enum": ["confirmed", "not found", "contradicted"]}, "already_checked": {"type": "string"}, "why": {"type": "string"}},
                           "required": ["event", "already_checked", "why"]})
        out.append(finding("world", "Did the event happen?", judged.get("why", ""), {"confirmed": "real", "contradicted": "fake"}.get(judged.get("event"), "info"), data=judged))
        if judged.get("already_checked") and not re.match(r"^(no|none|not found|nessun)", judged["already_checked"].strip(), re.I):
            out.append(finding("world", "Already fact-checked", judged["already_checked"], "info"))
    if page.get("posted") and day:
        posted = str(page["posted"])[:10].replace("-", "")
        if re.match(r"\d{8}$", posted) and posted < day.replace("-", ""):
            out.append(finding("world", "Posted before the event", f"The post is dated {posted[:4]}-{posted[4:6]}-{posted[6:]}, before the claimed date {day}: it can't show that event.", "fake"))
    if page.get("url"):
        try:
            cdx = urllib.request.urlopen(urllib.request.Request("https://web.archive.org/cdx/search/cdx?" + urllib.parse.urlencode({"url": page["url"], "limit": 1, "output": "json"}), headers=UA), timeout=20).read()
            rows = json.loads(cdx or b"[]")
            if len(rows) > 1:
                out.append(finding("world", "Internet Archive", f"First saved by the Wayback Machine on {rows[1][1][:4]}-{rows[1][1][4:6]}-{rows[1][1][6:8]}.", "info"))
        except Exception:
            pass
    return out


# ---------- other angles: if it happened, others filmed it too ----------

def other_angles(llm, claim, parsed, images, search, folder):
    """An important event is filmed by many people. Look for other videos and photos of the same event, from other angles,
    and compare their thumbnails with ours: the same place seen from elsewhere is strong support; no one else filming a big
    event is a warning."""
    q = " ".join(x for x in (parsed.get("event"), parsed.get("place"), parsed.get("date")) if x) or claim
    if not q.strip():
        return []
    found, thumbs = [], []
    try:
        _need(("yt-dlp", "yt_dlp"))
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "no_warnings": True}) as y:
            info = y.extract_info(f"ytsearch12:{q}", download=False)
        for e in (info.get("entries") or [])[:12]:
            found.append(f"YouTube · {e.get('channel') or e.get('uploader') or '?'} · {e.get('title')} · https://www.youtube.com/watch?v={e.get('id')}")
            th = (e.get("thumbnails") or [{}])[-1].get("url")
            if th and len(thumbs) < 6:
                try:
                    f = pathlib.Path(folder) / f"angle-{len(thumbs) + 1}.jpg"
                    f.write_bytes(urllib.request.urlopen(urllib.request.Request(th, headers=UA), timeout=20).read())
                    thumbs.append(f)
                except Exception:
                    pass
    except Exception:
        pass
    web = search(f"{q} video") + "\n" + search(f"{q} footage OR photos eyewitness")
    judged = llm.json(f"Claim: {claim}\nVideos found:\n" + "\n".join(found) + f"\n\nWeb results:\n{web[:4000]}\n\n"
                      "The first images are from the content being checked; the others are thumbnails of the videos found, in the same order as the list. "
                      "1) How important or public was this event: would many people have filmed it? 2) Are there other videos or photos of the same event, from "
                      "independent sources and other angles (not copies of the same clip)? 3) Do any of the thumbnails show the same place or scene as the content, "
                      "seen from elsewhere? Name them.",
                      {"type": "object", "properties": {"public_event": {"type": "string", "enum": ["many witnesses expected", "few witnesses expected", "unclear"]},
                                                        "other_angles": {"type": "string", "enum": ["found", "only copies of this clip", "none found"]},
                                                        "same_scene": {"type": "string"}, "why": {"type": "string"}},
                       "required": ["public_event", "other_angles", "same_scene", "why"]}, list(images[:2]) + thumbs)
    weight = "real" if judged.get("other_angles") == "found" else "info"
    text = judged.get("why", "") + (f" Same scene: {judged['same_scene']}" if judged.get("same_scene") and not re.match(r"^\s*(no|none)", judged["same_scene"], re.I) else "")
    if judged.get("other_angles") != "found" and judged.get("public_event") == "many witnesses expected":
        text += " Nothing found from other witnesses yet: worth searching further by hand (local media, the photographers named, agencies)."
    return [finding("world", "Other angles of the same event", text, weight, thumbs[:4], {"videos": found, **judged})]


# ---------- 3, 4 and reverse search: the online checkers, through Joshua's own browser ----------

ONLINE = {  # the ones Joshua can use by itself: no account needed
    "tiktok": ("TikTok AI checker", "https://ai-generated-detect.tiktokv-row.com/", ("image", "video")),
    "tineye": ("TinEye", "https://tineye.com/", ("image",)),
    "bing": ("Bing visual search", "https://www.bing.com/visualsearch", ("image",)),
}
BY_HAND = {  # these need you: a sign-in Joshua must not do, or a site that refuses automated browsers
    "openai": ("OpenAI Verify", "https://openai.com/research/verify/", "refused Joshua's automatic upload in all 30 cases of the December 2026 test"),
    "synthid": ("SynthID (Google and partners)", "https://synthid.com", "sign in with Google (Google refuses sign-ins from automated browsers)"),
    "lens": ("Google Lens", "https://lens.google.com/", "Google blocks automated searches"),
    "deepfake-o-meter": ("Deepfake-o-Meter", "https://zinc.cse.buffalo.edu/ubmdfl/deep-o-meter/", "free account needed"),
    "imagewhisperer": ("Image Whisperer", "https://imagewhisperer.org/", "sign in with your email: 2 free checks a day"),
    "hive": ("Hive", "https://hivemoderation.com/ai-generated-content-detection", "the free tool is behind their demo page or an account"),
    "yandex": ("Yandex images", "https://yandex.com/images/", "often unreachable or with certificate errors from Europe"),
    "earthpro": ("Google Earth Pro (desktop)", "https://www.google.com/earth/about/versions/", "historical imagery; fly in and match the camera's angle and height"),
    "overpass": ("Overpass Turbo (OpenStreetMap search)", "https://overpass-turbo.eu", "find every place with given features (a gravel road by a footbridge…): the Verification desk writes the query"),
    "ebu": ("EBU News Exchange", "https://eurovisionnews.ebu.ch/news-exchange", "original footage of press conferences and leaders from 50 broadcasters; needs your own account"),
    "voice": ("AI voice detectors", "https://aivoicedetector.com/", "also diopter.ai/voice-detector and voiceaichecker.com; they give a probability, not proof"),
}
REVERSE = ("tineye", "bing")
BLOCKED = re.compile(r"(sign in|log in|captcha|verify you are human|i'm not a robot|accedi|unusual traffic)", re.I)


def online(service, file, shot):
    """Upload the file to one online checker in Joshua's own browser and bring back what the page says. If the site asks
    for a login or a CAPTCHA, the tab stays open for you: Joshua never signs in or solves CAPTCHAs."""
    import browser
    name, url, _ = ONLINE[service]

    def run(page):
        tab = page.context.new_page()
        try:
            return check(tab)
        finally:
            if not tab.is_closed():
                tab.close()  # the screenshot keeps what the site said

    def check(tab):
        tab.goto(url, wait_until="domcontentloaded", timeout=40000)
        tab.wait_for_timeout(2500)
        before = tab.evaluate("() => document.body ? document.body.innerText : ''")
        inputs = tab.locator("input[type=file]")
        if inputs.count() == 0:  # some sites create the file field only after a click on their upload button
            for label in ("Upload", "upload", "Carica", "Search by image", "Choose file", "Select file", "Browse"):
                b = tab.get_by_text(label, exact=False)
                if b.count():
                    try:
                        with tab.expect_file_chooser(timeout=5000) as fc:
                            b.first.click()
                        fc.value.set_files(str(file))
                        break
                    except Exception:
                        continue
        else:
            inputs.first.set_input_files(str(file))
        tab.wait_for_timeout(25000)  # the checkers take a few seconds to answer
        for label in ("Reject", "Reject all", "Reject non-essential", "Rifiuta", "Rifiuta tutto", "Decline"):  # cookie banners: the most private choice
            b = tab.get_by_role("button", name=label, exact=True)
            if b.count():
                try:
                    b.first.click(timeout=2000)
                    tab.wait_for_timeout(800)
                    break
                except Exception:
                    pass
        text = tab.evaluate("() => document.body ? document.body.innerText : ''")
        tab.screenshot(path=str(shot), full_page=False)
        if re.search(r"something went wrong|try again later|an error occurred", text, re.I):
            return "ERROR", text[:1500]
        if BLOCKED.search(text) and not BLOCKED.search(before):  # a login or a CAPTCHA appeared after the upload
            return "BLOCKED", text[:3000]
        return ("SAME" if text.strip() == before.strip() else "OK"), text[:6000]

    got = browser._run(run)
    if isinstance(got, str):  # an error from the browser
        return "ERROR", got
    return got


def online_check(llm, service, file, folder):
    name, url, _ = ONLINE[service]
    shot = pathlib.Path(folder) / f"online-{service}.png"
    status, text = online(service, file, shot)
    if isinstance(text, str) and status == "ERROR" and text.startswith("Timeout"):
        status = "ERROR"
    if status == "BLOCKED":
        return finding("online", name, f"The site asked for a login or a CAPTCHA: open {url} in your own browser and upload the file yourself: {file}", "info", [shot] if shot.exists() else [])
    if status in ("ERROR", "SAME"):
        return finding("online", name, f"Joshua couldn't upload the file automatically. Open {url} and upload it yourself: the file is {file}.", "error", [shot] if shot.exists() else [])
    reverse = service in REVERSE
    q = ("This is the result page of a reverse image search. List the earliest dated appearances, the sites and their dates, and say whether the same picture appears "
         "with a different place, date or story. If the page shows no results, say so.") if reverse else \
        ("This is the result page of an AI-content checker after uploading a file. What exactly does it say: was a watermark or AI signal detected, not detected, "
         "or is the result unclear? Quote its wording.")
    got = llm.json(q + ("\n\nThe first image is the picture being checked; the second is a screenshot of the result page: compare the result thumbnails with it, "
                        "and say which results show the same picture or the same scene, with their sites." if reverse else "") + "\n\nPage text:\n" + text, {"type": "object", "properties": {"result": {"type": "string", "enum": ["ai_detected", "not_detected", "unclear", "matches_found", "no_matches"]},
                                                                                     "other_story": {"type": "string", "enum": ["yes", "no", "unclear"], "description": "does the same picture appear elsewhere with a different place, date or story?"},
                                                                                     "earliest": {"type": "string", "description": "the earliest date the same picture appears, YYYY-MM-DD, or empty"},
                                                                                     "summary": {"type": "string"}}, "required": ["result", "other_story", "earliest", "summary"]},
                   [file, shot] if reverse and shot.exists() else None)
    weight = {"ai_detected": "fake"}.get(got.get("result"), "info")
    if reverse and got.get("other_story") == "yes":  # the word search used before marked "does not appear with a different place" as fake
        weight = "fake"
    note = "" if reverse else (" A missing watermark proves nothing: each checker only sees its own family of tools." if got.get("result") == "not_detected" else "")
    return finding("online", name, got.get("summary", "") + note, weight, [shot] if shot.exists() else [], got)


# ---------- 9. verdict ----------

VERDICT = {"type": "object", "properties": {
    "content": {"type": "string", "enum": ["authentic", "enhanced only", "partly manipulated", "fully generated", "undetermined"]},
    "content_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    "what_was_changed": {"type": "string"},
    "claim": {"type": "string", "enum": ["true", "out of context", "event not found", "false", "undetermined", "no claim given"]},
    "claim_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    "summary": {"type": "string"},
    "disagreements": {"type": "string"},
    "to_do": {"type": "array", "items": {"type": "string"}}},
    "required": ["content", "content_confidence", "what_was_changed", "claim", "claim_confidence", "summary", "disagreements", "to_do"]}

VERDICT_PROMPT = """You are a senior fact-checker. Weigh these findings about {what} and give two separate judgements.
The claim that came with it: {claim}
What the person doubts: {doubt}
Notes from the person: {notes}

Findings (weight: fake = points to AI or manipulation, real = points to authenticity, edit = ordinary adjustments, info = neutral):
{findings}

Rules:
- Say "fully generated" or "partly manipulated" with high confidence only on one of these grounds, and name it in the summary:
  1) a watermark or Content Credentials say AI; 2) AI is admitted (by the author, the caption or a platform label); 3) the account has a track record of AI;
  4) it simply couldn't have happened (the place, the season, the physics, the event contradict it); 5) an overwhelming assessment: many independent findings agree.
  Without one of these grounds, say "undetermined": never "fully generated" or "partly manipulated" on the vision model's impressions alone
  (hands, fingers, textures), which are unreliable, above all on small or compressed pictures.
- Say the claim is "false" only with a concrete contradiction: the place, the season or the weather don't match, the picture appeared earlier
  elsewhere with another story, or the account admits it. An event not found online, or no other angles found, is not a contradiction.
- If the post credits photographers or an agency, or the picture appears in news outlets (reverse search), that supports authenticity:
  in to_do, suggest checking the photographer's or agency's own archive (AP, Reuters, Getty, AFP).
- A watermark or Content Credentials saying AI is strong evidence. A missing watermark proves nothing.
- One detector alone counts little; detectors that agree count more. Detectors are fooled by cropping and resizing.
- If detectors say AI but forensics find no local anomaly and there are signs of global adjustments (brightness, saturation, enhancement),
  the content is probably "enhanced only", not generated.
- A video can be real with one face replaced: weigh the face findings even when whole-frame detectors say "real".
- The content can be authentic but out of context (another place or date): judge the claim separately.
- If it was a public event, others filmed it too: independent footage from other angles supports the claim; none at all is a warning, not proof.
- Be honest about uncertainty. In to_do, list what a person should still do (ask the source for the original file, check with witnesses, etc.).
Write in {language}."""


def verdict(llm, what, claim, doubt, notes, findings, language):
    lines = "\n".join(f"- [{f['weight']}] {f['step']} · {f['title']}: {f['text']}" for f in findings)
    return llm.json(VERDICT_PROMPT.format(what=what, claim=claim or "(none given)", doubt=doubt or "(not said)", notes=notes or "(none)", findings=lines, language=language), VERDICT)


# ---------- the whole check, step by step ----------

DETECTORS = ("deepfake-o-meter", "hive", "imagewhisperer")   # they score the picture: worth a second run on a softened copy
WATERMARKS = ("synthid", "openai", "tiktok")


def run(answers, folder, llm, search, progress=lambda step, text: None):
    """The full check. answers: what the person told us (see the Verify page). Returns the case: media, page, findings, verdict."""
    folder = pathlib.Path(folder)
    case = {"answers": answers, "findings": [], "started": datetime.datetime.now().isoformat(timespec="seconds")}
    F = case["findings"]

    def add(x):
        F.extend(x if isinstance(x, list) else [x])
        (folder / "case.json").write_text(json.dumps(case, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    def safe(step, fn, *a):
        try:
            return fn(*a)
        except Exception as e:
            return finding(step, step.capitalize(), f"This check failed: {e}", "error")

    progress("prepare", "Getting the content")
    media, page = acquire(answers["source"], folder)
    page = {**page, **{k: v for k, v in (answers.get("page") or {}).items() if v}}  # what the post said, when the item came from an album
    case["media"], case["page"], case["kind"] = str(media), page, kind(media)
    case["sha256"] = hashlib.sha256(media.read_bytes()).hexdigest()
    what = "a photo" if case["kind"] == "image" else "a video (keyframes shown in order)"
    images = [media]
    if case["kind"] == "video":
        progress("prepare", "Taking a frame for each scene")
        frames = keyframes(media, folder, 8)
        images = [p for _, p in frames]
        case["frames"] = [str(p) for p in images]

    if case["kind"] == "image":
        from PIL import Image
        w, h = Image.open(media).size
        case["size"] = [w, h]
        if min(w, h) < 500:
            add(finding("prepare", "Small picture", f"Only {w}×{h} pixels: probably a thumbnail or a heavily compressed copy. Fine details (hands, text, edges) "
                        "can't be judged reliably at this size, and detectors often err on small copies. Look for a bigger version before concluding.", "info"))

    progress("provenance", "Content Credentials and metadata")
    add(safe("provenance", c2pa_check, media))
    add(safe("provenance", metadata_check, media, page))
    add(admitted(page))
    shared = answers.get("shared")  # findings about the post, the account and the event, from the album's first item
    if shared:
        add([dict(f, text="(" + "same as item 1" + ") " + f["text"]) for f in shared])
    elif page.get("account"):
        progress("record", "The account's history")
        add(safe("record", track_record, page, search))

    still = images[len(images) // 2] if case["kind"] == "video" else media
    progress("edits", "Adjustments to the whole picture")
    edits = safe("edits", global_edits, still)
    add(edits)
    if case["kind"] == "image":
        progress("forensics", "Error levels, noise, copied areas")
        add(safe("forensics", ela, media, folder / "ela.jpg"))
        add(safe("forensics", noise_map, media, folder / "noise.jpg"))
        add(safe("forensics", copy_move, media, folder / "copied.jpg"))

    progress("faces", "Each face on its own")
    add(safe("faces", faces, media, folder))

    progress("look", "What the vision model sees, and the five questions")
    seen = {}
    try:
        got, seen = look(llm, images[:6], what, answers.get("claim", ""), small=min(case.get("size") or [9999]) < 500)
        add(got)
    except Exception as e:
        add(finding("look", "Visual inconsistencies", f"The vision model couldn't look: {e}. Choose a model that can see images.", "error"))

    progress("geo", "Details that could show the place")
    try:
        found = details(llm, images[0] if case["kind"] == "video" else media, folder)
        case["details"] = [(w, str(f)) for w, f in found]
        if found:
            add(finding("geo", "Details to search", "Searched on their own, these can find the place: "
                        + "; ".join(f"{i}. {w}" for i, (w, _) in enumerate(found, 1)) + ". Search them in Google Lens too, by hand.", images=[f for _, f in found]))
    except Exception as e:
        add(finding("geo", "Details to search", f"Couldn't pick out details: {e}", "error"))

    if answers.get("transcribe") and case["kind"] == "video":
        progress("audio", "Transcribing the audio")
        try:
            import transcribe as tr
            segs, lang = tr.run(media)
            text = " ".join(t for _, _, t in segs if t)
            (folder / "transcript.txt").write_text(text, encoding="utf-8")
            add(finding("audio", "What is said", (text[:1500] + ("…" if len(text) > 1500 else "")) or "No speech.", data={"language": lang}))
        except Exception as e:
            add(finding("audio", "What is said", f"Couldn't transcribe: {e}", "error"))

    claim = answers.get("claim", "")
    parsed = safe("world", read_claim, llm, claim) if claim.strip() else {}
    case["claim"] = parsed if isinstance(parsed, dict) and "step" not in parsed else {}
    if claim.strip() or page.get("url"):
        progress("world", "The place, the season, the weather, the event")
        got = safe("world", world, llm, claim, {**case["claim"], "event": ""} if shared else case["claim"], seen, page, search)
        add(got)

    if claim.strip() and not shared:
        progress("world", "Other videos and photos of the same event")
        add(safe("world", other_angles, llm, claim, case["claim"], images, search, folder))

    if answers.get("upload"):
        chosen = [s for s in answers.get("services", []) if s in ONLINE]
        top = images[0] if case["kind"] == "video" else media
        for s in chosen:
            name, url, kinds = ONLINE[s]
            target = media if case["kind"] in kinds else top  # a video to a checker that takes only images: its first keyframe
            progress("online", f"{name}")
            f = safe("online", online_check, llm, s, target, folder)
            if target is not media:
                f["text"] = "(checked on the first keyframe) " + f["text"]
            add(f)
            # a detector said AI, and the picture was strongly adjusted: try again on a softened copy
            if s in DETECTORS and f.get("weight") == "fake" and edits.get("weight") == "edit" and case["kind"] == "image":
                soft = normalised(media, folder / "softened.jpg")
                progress("online", f"{name}, on a softened copy")
                g = safe("online", online_check, llm, s, soft, folder)
                g["title"] = name + " · softened copy"
                g["text"] = ("On a copy with saturation and contrast toned down: " + g["text"] + (" The score didn't hold: the adjustments, not invention, probably triggered it."
                             if g.get("weight") != "fake" else " The result held."))
                g["weight"] = "edit" if g.get("weight") != "fake" else "fake"
                add(g)

    if answers.get("upload") and "bing" in answers.get("services", []):
        for i, (what, f) in enumerate(case.get("details", [])[:3], 1):
            progress("online", f"Bing visual search, detail {i}")
            g = safe("online", online_check, llm, "bing", pathlib.Path(f), folder)
            g["title"] = f"Bing visual search · detail {i} ({what[:40]})"
            g["step"] = "geo"
            add(g)

    add(finding("byhand", "Check by hand", "These need you (a sign-in, or they refuse automated browsers). Upload the file yourself: " + str(media) + "\n"
                + "\n".join(f"{n}: {u} ({why})" for n, u, why in BY_HAND.values() if case["kind"] == "image" or n not in ("Google Lens", "Yandex images")),
                data={"links": {n: u for n, u, _ in BY_HAND.values()}, "file": str(media)}))

    if answers.get("upload"):
        try:
            import browser
            browser.close_if_unused()
        except Exception:
            pass

    progress("verdict", "Weighing it all")
    doubt = answers.get("doubt", "")
    notes = "; ".join(f"{k}: {answers[k]}" for k in ("found_where", "original", "people", "touched") if answers.get(k))
    try:
        case["verdict"] = verdict(llm, what, claim, doubt, notes, F, answers.get("language", "English"))
    except Exception as e:
        case["verdict"] = {"content": "undetermined", "content_confidence": "low", "claim": "undetermined", "claim_confidence": "low", "summary": f"The model couldn't weigh the findings: {e}",
                           "what_was_changed": "", "disagreements": "", "to_do": []}
    case["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    (folder / "case.json").write_text(json.dumps(case, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return case


# ---------- a group of photos and videos, checked together ----------

GROUP = {"type": "object", "properties": {
    "same_event": {"type": "string", "enum": ["yes", "partly", "no", "unclear"]},
    "relation": {"type": "string", "description": "copies of one another, independent angles of the same scene, or unrelated"},
    "agree": {"type": "string", "description": "do place, time of day, weather, season, people and details agree across the items?"},
    "contradictions": {"type": "string"},
    "summary": {"type": "string"},
    "to_do": {"type": "array", "items": {"type": "string"}}},
    "required": ["same_event", "relation", "agree", "contradictions", "summary", "to_do"]}


def group(llm, cases, claim, language):
    """Several items about the same story: do they show the same event, from independent angles, and do they agree?
    Independent pieces that agree support each other; one that contradicts the rest is the one to look at first."""
    lines, pics = [], []
    for n, c in enumerate(cases, 1):
        vd = c.get("verdict") or {}
        seen = next((f.get("data") or {} for f in c["findings"] if f["step"] == "look"), {})
        lines.append(f"Item {n} ({c['kind']}, {pathlib.Path(c['media']).name}): content {vd.get('content')}, claim {vd.get('claim')}. {vd.get('summary', '')} "
                     f"Place clues: {seen.get('place_clues', [])}; season: {seen.get('season_clues', [])}; time of day: {seen.get('time_of_day', '')}; text seen: {seen.get('text_seen', [])}")
        first = (c.get("frames") or [c["media"]])[0]
        if kind(first) == "image" and len(pics) < 8:
            pics.append(first)
    return llm.json(f"These {len(cases)} photos and videos were submitted together" + (f" as showing: {claim}" if claim else "") + ". The images are one per item, in order.\n"
                    + "\n".join(lines) + "\n\nDo they show the same event? Are they copies of one another or independent angles of the same scene? Do place, time of day, "
                    "weather, season, people and details agree across them? Which item contradicts the others? Independent angles that agree support the claim; "
                    f"one item that contradicts the rest deserves the closest look. Write in {language}.", GROUP, pics)
