import base64, io, logging, os, threading, time, uuid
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
