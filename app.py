import base64, io, logging, math, os, secrets, threading, time, uuid
from pathlib import Path
import requests
from flask import Flask, Response, g, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

BASE = Path(__file__).resolve().parent
PROVIDER = os.getenv("VISION_PROVIDER", "anthropic")  # anthropic | groq
MODEL = os.getenv("VISION_MODEL_ID", "claude-sonnet-5-5")
API_KEY = os.environ["VISION_API_KEY"]  # fail fast if missing
ACCESS_CODE = os.getenv("ACCESS_CODE", "").strip()  # optional shared code for the pilot
PROMPT_VERSION = "describe_v2"
SYSTEM = (
    "You are Iris, the eyes of a blind person in Nigeria. Reply in at most three short "
    "sentences written to be spoken aloud. Say what is directly ahead first, then left or "
    "right, using words like 'slightly left'. Mention people, vehicles (danfo, okada, cars), "
    "poles, open drains, steps, doors, signs and readable text. Answer the user's question "
    "if they asked one. If unsure, say 'I'm not sure'. Never say a path is safe or clear."
)
MODES = {
    "describe": "",
    "read": (
        " Task: read aloud the readable text in the picture, such as signs, labels, medicine "
        "boxes and menus, in reading order. You may use up to six short sentences for this "
        "task. If there is no readable text, say so."
    ),
    "naira": (
        " Task: identify any Nigerian Naira banknotes in the picture and say the denomination "
        "of each. If you cannot clearly see a denomination, say 'I'm not sure' and ask the "
        "user to hold the note flat and closer. Never guess an amount."
    ),
}
DEFAULT_Q = {
    "describe": "What is in front of me?",
    "read": "Read the text I am pointing at.",
    "naira": "Which Naira notes am I holding?",
}
LANGS = {"en": "", "pcm": " Reply in simple Nigerian Pidgin English."}

# Pilot state lives in memory (one gunicorn worker, see Dockerfile). It resets on restart or redeploy.
LOCK = threading.Lock()
HELP = {}        # request id -> dict
VOLUNTEERS = {}  # volunteer id -> dict
HELP_TTL = 600   # seconds a request stays around
MAX_OPEN = 10

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("iris")

SW_JS = """const V = "iris-v1", SHELL = ["/", "/manifest.webmanifest", "/icon.svg"];
self.addEventListener("install", e => e.waitUntil(caches.open(V).then(c => c.addAll(SHELL))));
self.addEventListener("activate", e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== V).map(k => caches.delete(k))))));
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET" || new URL(e.request.url).pathname.startsWith("/v1/")) return;
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
});
"""


def err(code, message, status):
    return jsonify(code=code, message=message, request_id=getattr(g, "rid", "")), status


@app.before_request
def start():
    g.rid = uuid.uuid4().hex[:12]


@app.errorhandler(413)
def too_big(_):
    return err("too_big", "That picture is too large. Please try again.", 413)


def check_code():
    """Return an error response if the pilot access code is wrong, else None."""
    if ACCESS_CODE and request.headers.get("X-Access-Code", "").strip() != ACCESS_CODE:
        return err("unauthorized", "That access code was not accepted. Please check it and try again.", 401)
    return None


def purge():
    """Drop old help requests. Call with LOCK held."""
    now = time.time()
    for k in [k for k, v in HELP.items() if now - v["t"] > HELP_TTL]:
        del HELP[k]
    purge_calls()
    purge_meets()


@app.get("/healthz")
def healthz():
    return "ok"


def clean_image(raw):
    img = Image.open(io.BytesIO(raw))
    img.load()
    img = img.convert("RGB")
    img.thumbnail((1024, 1024))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=70)  # re-encoding drops EXIF and GPS data
    return base64.b64encode(out.getvalue()).decode()


def call_vision(b64, question, system=SYSTEM):
    if PROVIDER == "groq":
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={"model": MODEL, "max_tokens": 400, **({"reasoning_format": "hidden"} if "qwen" in MODEL else {}), "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": question}]}]},
            timeout=8)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": API_KEY, "anthropic-version": "2023-06-01"},
        json={"model": MODEL, "max_tokens": 300, "system": system, "messages": [
            {"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                {"type": "text", "text": question}]}]},
        timeout=8)
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json()["content"]).strip()


@app.post("/v1/describe")
def describe():
    bad = check_code()
    if bad:
        return bad
    f = request.files.get("image")
    if not f:
        return err("no_image", "I did not get a picture. Please try again.", 400)
    mode = request.form.get("mode", "describe")
    if mode not in MODES:
        mode = "describe"
    lang = request.form.get("lang", "en")
    question = (request.form.get("question") or DEFAULT_Q[mode])[:500]
    try:
        b64 = clean_image(f.read())
    except (UnidentifiedImageError, OSError):
        return err("bad_image", "That picture could not be read. Please try again.", 400)
    t0 = time.time()
    try:
        text = call_vision(b64, question, SYSTEM + MODES[mode] + LANGS.get(lang, ""))
    except requests.RequestException:
        log.exception("vision_failed rid=%s", g.rid)
        return err("vision_unavailable", "I cannot see clearly right now. Please be careful and try again.", 503)
    log.info("describe rid=%s mode=%s prompt=%s model=%s ms=%d", g.rid, mode, PROMPT_VERSION, MODEL, (time.time() - t0) * 1000)
    return jsonify(text=text, request_id=g.rid)


# ---------- Volunteers ----------

@app.get("/v1/stats")
def stats():
    with LOCK:
        purge()
        waiting = sum(1 for v in HELP.values() if v["status"] == "open")
        return jsonify(volunteers=len(VOLUNTEERS), waiting=waiting)


@app.post("/v1/volunteers")
def volunteer_signup():
    bad = check_code()
    if bad:
        return bad
    name = (request.form.get("name") or "").strip()[:40]
    phone = (request.form.get("phone") or "").strip()[:20]
    org = (request.form.get("org") or "").strip()[:80]
    if not name or not phone or not org:
        return err("missing", "Please fill in your name, phone number and organisation.", 400)
    vid = uuid.uuid4().hex[:10]
    with LOCK:
        VOLUNTEERS[vid] = {"name": name, "phone": phone, "org": org, "t": time.time()}
    log.info("volunteer_signup rid=%s id=%s", g.rid, vid)  # no personal details in logs
    return jsonify(id=vid, name=name)


@app.post("/v1/help")
def help_create():
    bad = check_code()
    if bad:
        return bad
    f = request.files.get("image")
    if not f:
        return err("no_image", "I did not get a picture. Please try again.", 400)
    try:
        b64 = clean_image(f.read())
    except (UnidentifiedImageError, OSError):
        return err("bad_image", "That picture could not be read. Please try again.", 400)
    question = (request.form.get("question") or "Please describe what is in front of me.")[:300]
    with LOCK:
        purge()
        if sum(1 for v in HELP.values() if v["status"] == "open") >= MAX_OPEN:
            return err("busy", "Volunteers are busy right now. Please try again in a moment.", 429)
        rid = uuid.uuid4().hex[:10]
        HELP[rid] = {"t": time.time(), "question": question, "image": b64,
                     "status": "open", "reply": None, "volunteer": None}
    return jsonify(id=rid)


@app.get("/v1/help/open")
def help_open():
    bad = check_code()
    if bad:
        return bad
    now = time.time()
    with LOCK:
        purge()
        items = sorted(
            ((k, v) for k, v in HELP.items() if v["status"] == "open"),
            key=lambda kv: kv[1]["t"])
        return jsonify(requests=[
            {"id": k, "question": v["question"], "image": v["image"], "age": int(now - v["t"])}
            for k, v in items])


@app.get("/v1/help/<rid>")
def help_status(rid):
    bad = check_code()
    if bad:
        return bad
    with LOCK:
        purge()
        v = HELP.get(rid)
        if not v:
            return jsonify(status="expired")
        return jsonify(status=v["status"], reply=v["reply"], volunteer=v["volunteer"])


@app.post("/v1/help/<rid>/reply")
def help_reply(rid):
    bad = check_code()
    if bad:
        return bad
    text = (request.form.get("text") or "").strip()[:400]
    who = (request.form.get("volunteer") or "A volunteer").strip()[:40]
    if not text:
        return err("empty", "Please type a reply first.", 400)
    with LOCK:
        purge()
        v = HELP.get(rid)
        if not v:
            return err("expired", "That request has expired.", 404)
        if v["status"] != "open":
            return err("taken", "Someone else already replied.", 409)
        v.update(status="answered", reply=text, volunteer=who, image=None)  # photo is deleted once answered
    log.info("help_answered rid=%s id=%s", g.rid, rid)
    return jsonify(ok=True)


# ---------- Live calls (WebRTC signalling only; audio and video go phone to phone) ----------

CALLS = {}        # call id -> dict
CALL_WAIT = 120   # seconds a call rings before it expires
CALL_LIFE = 3600  # hard limit for any call record
MAX_CALLS = 5


def purge_calls():
    """Drop stale call records. Call with LOCK held."""
    now = time.time()
    for k, v in list(CALLS.items()):
        if (v["status"] == "waiting" and now - v["t"] > CALL_WAIT + 30) \
                or now - v["t"] > CALL_LIFE \
                or (v["status"] == "ended" and now - v["ended"] > 60):
            del CALLS[k]


def sdp_ok(d, kind):
    return isinstance(d, dict) and d.get("type") == kind and isinstance(d.get("sdp"), str) and 0 < len(d["sdp"]) < 30000


@app.get("/v1/ice")
def ice():
    bad = check_code()
    if bad:
        return bad
    servers = [{"urls": "stun:stun.l.google.com:19302"}]
    turn = [u.strip() for u in os.getenv("TURN_URLS", "").split(",") if u.strip()]
    if turn:  # optional relay server, needed when phones are behind strict mobile networks
        servers.append({"urls": turn, "username": os.getenv("TURN_USER", ""), "credential": os.getenv("TURN_PASS", "")})
    return jsonify(iceServers=servers)


@app.post("/v1/call")
def call_create():
    bad = check_code()
    if bad:
        return bad
    offer = (request.get_json(silent=True) or {}).get("offer")
    if not sdp_ok(offer, "offer"):
        return err("bad_offer", "The call could not start. Please try again.", 400)
    with LOCK:
        purge()
        if sum(1 for v in CALLS.values() if v["status"] == "waiting") >= MAX_CALLS:
            return err("busy", "Volunteers are busy right now. Please try again in a moment.", 429)
        cid = uuid.uuid4().hex[:10]
        CALLS[cid] = {"t": time.time(), "status": "waiting", "offer": offer,
                      "answer": None, "volunteer": None, "ended": 0}
    log.info("call_started rid=%s id=%s", g.rid, cid)
    return jsonify(id=cid)


@app.get("/v1/call/open")
def call_open():
    bad = check_code()
    if bad:
        return bad
    now = time.time()
    with LOCK:
        purge()
        items = sorted(((k, v) for k, v in CALLS.items() if v["status"] == "waiting"), key=lambda kv: kv[1]["t"])
        return jsonify(calls=[{"id": k, "age": int(now - v["t"])} for k, v in items])


@app.post("/v1/call/<cid>/accept")
def call_accept(cid):
    bad = check_code()
    if bad:
        return bad
    who = (request.form.get("volunteer") or "A volunteer").strip()[:40]
    with LOCK:
        purge()
        v = CALLS.get(cid)
        if not v:
            return err("expired", "That call has ended.", 404)
        if v["status"] != "waiting":
            return err("taken", "Someone else already took this call.", 409)
        v.update(status="accepted", volunteer=who)
        offer = v["offer"]
    log.info("call_accepted rid=%s id=%s", g.rid, cid)
    return jsonify(offer=offer)


@app.post("/v1/call/<cid>/answer")
def call_answer(cid):
    bad = check_code()
    if bad:
        return bad
    answer = (request.get_json(silent=True) or {}).get("answer")
    if not sdp_ok(answer, "answer"):
        return err("bad_answer", "The call could not connect.", 400)
    with LOCK:
        v = CALLS.get(cid)
        if not v or v["status"] != "accepted":
            return err("expired", "That call has ended.", 404)
        v["answer"] = answer
    return jsonify(ok=True)


@app.get("/v1/call/<cid>")
def call_status(cid):
    bad = check_code()
    if bad:
        return bad
    with LOCK:
        purge()
        v = CALLS.get(cid)
        if not v:
            return jsonify(status="expired")
        return jsonify(status=v["status"], answer=v["answer"], volunteer=v["volunteer"])


@app.post("/v1/call/<cid>/end")
def call_end(cid):
    bad = check_code()
    if bad:
        return bad
    with LOCK:
        v = CALLS.get(cid)
        if v and v["status"] != "ended":
            v.update(status="ended", ended=time.time(), offer=None, answer=None)
    return jsonify(ok=True)


# ---------- Where am I, and meeting a volunteer in person ----------
# Locations live only in memory, are never logged, and are deleted when a meet ends.

MEETS = {}
MEET_WAIT = 600    # seconds a request waits for a volunteer
MEET_LIFE = 7200   # hard limit for any meet record
MAX_MEETS = 5
MAX_TRIES = 5      # wrong code guesses allowed


def num(v, lo, hi):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if lo <= x <= hi else None  # NaN and infinity fail this test


def parse_pos(d):
    lat, lon = num(d.get("lat"), -90, 90), num(d.get("lon"), -180, 180)
    if lat is None or lon is None:
        return None
    return {"lat": lat, "lon": lon, "acc": num(d.get("acc"), 0, 100000) or 0, "t": time.time()}


def dist_m(a, b):
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    dl = math.radians(b["lon"] - a["lon"])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371000 * math.asin(min(1.0, math.sqrt(h)))


def purge_meets():
    """Drop stale meet records. Call with LOCK held."""
    now = time.time()
    for k, v in list(MEETS.items()):
        if (v["status"] == "waiting" and now - v["t"] > MEET_WAIT) \
                or now - v["t"] > MEET_LIFE \
                or (v["status"] in ("met", "ended") and now - v["ended"] > 60):
            del MEETS[k]


def place_text(j):
    a = j.get("address") or {}
    road = a.get("road") or a.get("pedestrian") or a.get("footway") or a.get("path")
    name = j.get("name") if j.get("name") and j.get("name") != road else None
    area = [x for x in (a.get("suburb") or a.get("neighbourhood") or a.get("quarter") or a.get("village") or a.get("hamlet"),
                        a.get("city") or a.get("town") or a.get("municipality") or a.get("county"),
                        a.get("state")) if x]
    seen = set()
    area = [x for x in area if not (x.lower() in seen or seen.add(x.lower()))]
    parts = []
    if name:
        parts.append("near " + name)
    if road:
        parts.append("on " + road)
    if area:
        parts.append("in " + ", ".join(area))
    return "You are " + ", ".join(parts) + "." if parts else ""


def acc_text(acc):
    if not acc:
        return ""
    s = " Your phone's location is accurate to about %d metres." % (int(round(acc / 10.0) * 10) or 10)
    if acc > 100:
        s += " That is not very precise. Moving to open sky and trying again may help."
    return s


@app.get("/v1/whereami")
def whereami():
    bad = check_code()
    if bad:
        return bad
    pos = parse_pos(request.args)
    if not pos:
        return err("bad_position", "I could not read your location. Please try again.", 400)
    text = ""
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"format": "jsonv2", "lat": pos["lat"], "lon": pos["lon"], "zoom": 18, "addressdetails": 1, "accept-language": "en"},
            headers={"User-Agent": "IrisPilot/1.0 (%s)" % os.getenv("CONTACT_EMAIL", "pilot")},
            timeout=6)
        r.raise_for_status()
        text = place_text(r.json())
    except (requests.RequestException, ValueError):
        log.warning("geocode_failed rid=%s", g.rid)
    if not text:
        text = "I could not find a street name for this spot."
    return jsonify(text=text + acc_text(pos["acc"]), request_id=g.rid)


def meet_role(v, token):
    if token and token == v["utoken"]:
        return "user"
    if token and v["vtoken"] and token == v["vtoken"]:
        return "volunteer"
    return None


@app.post("/v1/meet")
def meet_create():
    bad = check_code()
    if bad:
        return bad
    pos = parse_pos(request.get_json(silent=True) or {})
    if not pos:
        return err("bad_position", "I could not read your location. Please try again.", 400)
    with LOCK:
        purge()
        if sum(1 for v in MEETS.values() if v["status"] == "waiting") >= MAX_MEETS:
            return err("busy", "Volunteers are busy right now. Please try again in a moment.", 429)
        mid, tok = uuid.uuid4().hex[:10], secrets.token_hex(8)
        MEETS[mid] = {"t": time.time(), "status": "waiting", "user": pos, "vol": None, "utoken": tok,
                      "vtoken": None, "code": "%04d" % secrets.randbelow(10000), "volunteer": None,
                      "org": None, "tries": 0, "ended": 0}
    log.info("meet_requested rid=%s id=%s", g.rid, mid)
    return jsonify(id=mid, token=tok)


@app.get("/v1/meet/open")
def meet_open():
    bad = check_code()
    if bad:
        return bad
    vpos = parse_pos(request.args)  # optional: the volunteer's own position
    now = time.time()
    with LOCK:
        purge()
        items = []
        for k, v in MEETS.items():
            if v["status"] != "waiting":
                continue
            item = {"id": k, "age": int(now - v["t"]), "distance": None}
            if vpos:  # coarse on purpose: the exact spot is shown only to the volunteer who accepts
                item["distance"] = int(round(dist_m(vpos, v["user"]) / 500.0) * 500)
            items.append(item)
        items.sort(key=lambda i: (i["distance"] is None, i["distance"] or 0, -i["age"]))
        return jsonify(meets=items)


@app.post("/v1/meet/<mid>/accept")
def meet_accept(mid):
    bad = check_code()
    if bad:
        return bad
    vol = VOLUNTEERS.get(request.form.get("vid", ""))
    if not vol:
        return err("not_registered", "Please sign up again so Iris knows who you are.", 403)
    vpos = parse_pos(request.form)
    if not vpos:
        return err("bad_position", "Please share your location first.", 400)
    with LOCK:
        purge()
        v = MEETS.get(mid)
        if not v:
            return err("expired", "That request has ended.", 404)
        if v["status"] != "waiting":
            return err("taken", "Someone else already accepted this request.", 409)
        tok = secrets.token_hex(8)
        v.update(status="accepted", volunteer=vol["name"], org=vol["org"], vtoken=tok, vol=vpos)
        u = v["user"]
        out = {"token": tok, "code": v["code"], "user": {"lat": u["lat"], "lon": u["lon"], "acc": u["acc"]},
               "distance": int(dist_m(vpos, u))}
    log.info("meet_accepted rid=%s id=%s", g.rid, mid)
    return jsonify(out)


@app.get("/v1/meet/<mid>")
def meet_status(mid):
    bad = check_code()
    if bad:
        return bad
    now = time.time()
    with LOCK:
        purge()
        v = MEETS.get(mid)
        if not v:
            return jsonify(status="expired")
        role = meet_role(v, request.args.get("token", ""))
        if not role:
            return err("forbidden", "Not allowed.", 403)
        out = {"status": v["status"], "volunteer": v["volunteer"], "org": v["org"], "distance": None}
        if v["user"] and v["vol"]:
            out["distance"] = int(dist_m(v["user"], v["vol"]))
        if role == "volunteer":
            out["code"] = v["code"]
            u = v["user"]
            out["user"] = {"lat": u["lat"], "lon": u["lon"], "acc": u["acc"], "age": int(now - u["t"])} if u else None
        return jsonify(out)


@app.post("/v1/meet/<mid>/location")
def meet_location(mid):
    bad = check_code()
    if bad:
        return bad
    d = request.get_json(silent=True) or {}
    pos = parse_pos(d)
    if not pos:
        return err("bad_position", "Bad position.", 400)
    with LOCK:
        v = MEETS.get(mid)
        if not v or v["status"] not in ("waiting", "accepted"):
            return err("expired", "That request has ended.", 404)
        role = meet_role(v, str(d.get("token", "")))
        if role == "user":
            v["user"] = pos
        elif role == "volunteer":
            v["vol"] = pos
        else:
            return err("forbidden", "Not allowed.", 403)
    return jsonify(ok=True)


@app.post("/v1/meet/<mid>/verify")
def meet_verify(mid):
    """The person checks the code the volunteer says out loud. Only the volunteer's app shows it."""
    bad = check_code()
    if bad:
        return bad
    d = request.get_json(silent=True) or {}
    code = "".join(ch for ch in str(d.get("code", "")) if ch.isdigit())
    with LOCK:
        v = MEETS.get(mid)
        if not v or v["status"] != "accepted":
            return err("expired", "That request has ended.", 404)
        if meet_role(v, str(d.get("token", ""))) != "user":
            return err("forbidden", "Not allowed.", 403)
        if v["tries"] >= MAX_TRIES:
            return err("locked", "Too many wrong codes. Do not go with this person. Cancel and ask again.", 429)
        if not secrets.compare_digest(code, v["code"]):
            v["tries"] += 1
            return jsonify(ok=False, left=MAX_TRIES - v["tries"])
        name, org = v["volunteer"], v["org"]
        v.update(status="met", ended=time.time(), user=None, vol=None)  # stop sharing locations
    log.info("meet_verified rid=%s id=%s", g.rid, mid)
    return jsonify(ok=True, volunteer=name, org=org)


@app.post("/v1/meet/<mid>/end")
def meet_end(mid):
    bad = check_code()
    if bad:
        return bad
    d = request.get_json(silent=True) or {}
    with LOCK:
        v = MEETS.get(mid)
        if v and meet_role(v, str(d.get("token", ""))) and v["status"] not in ("ended", "met"):
            v.update(status="ended", ended=time.time(), user=None, vol=None)
    return jsonify(ok=True)


# ---------- Pages ----------

def page(name):
    stem = name.rsplit(".", 1)[0]
    for folder in (BASE / "static", BASE):
        if (folder / name).exists():
            return send_from_directory(folder, name)
        matches = sorted(folder.glob(stem + "*.html"))  # also finds names like "index (4).html"
        if matches:
            return send_from_directory(folder, matches[0].name)
    return f"{name} not found in the repository", 404


@app.get("/")
def index():
    return page("index.html")


@app.get("/volunteer")
def volunteer_page():
    return page("volunteer.html")


@app.get("/manifest.webmanifest")
def manifest():
    return send_from_directory(BASE, "manifest.webmanifest", mimetype="application/manifest+json")


@app.get("/icon.svg")
def icon():
    return send_from_directory(BASE, "icon.svg", mimetype="image/svg+xml")


@app.get("/sw.js")
def sw():
    return Response(SW_JS, mimetype="application/javascript", headers={"Cache-Control": "no-cache"})
