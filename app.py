import base64, io, logging, os, time, uuid
from pathlib import Path
import requests
from flask import Flask, Response, g, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

BASE = Path(__file__).resolve().parent
PROVIDER = os.getenv("VISION_PROVIDER", "anthropic")  # anthropic | groq
MODEL = os.getenv("VISION_MODEL_ID", "claude-sonnet-5-5")
API_KEY = os.environ["VISION_API_KEY"]  # fail fast if missing
ACCESS_CODE = os.getenv("ACCESS_CODE", "").strip()  # optional shared code for the pilot
PROMPT_VERSION = "describe_v1"
SYSTEM = (
    "You are Iris, the eyes of a blind person in Nigeria. Reply in at most three short "
    "sentences written to be spoken aloud. Say what is directly ahead first, then left or "
    "right, using words like 'slightly left'. Mention people, vehicles (danfo, okada, cars), "
    "poles, open drains, steps, doors, signs and readable text. Answer the user's question "
    "if they asked one. If unsure, say 'I'm not sure'. Never say a path is safe or clear."
)

SW_JS = """const V = "iris-v1", SHELL = ["/", "/manifest.webmanifest", "/icon.svg"];
self.addEventListener("install", e => e.waitUntil(caches.open(V).then(c => c.addAll(SHELL))));
self.addEventListener("activate", e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== V).map(k => caches.delete(k))))));
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET" || new URL(e.request.url).pathname.startsWith("/v1/")) return;
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
});
"""

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("iris")


def err(code, message, status):
    return jsonify(code=code, message=message, request_id=getattr(g, "rid", "")), status


@app.before_request
def start():
    g.rid = uuid.uuid4().hex[:12]


@app.errorhandler(413)
def too_big(_):
    return err("too_big", "That picture is too large. Please try again.", 413)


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


def call_vision(b64, question):
    if PROVIDER == "groq":
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={"model": MODEL, "max_tokens": 400, **({"reasoning_format": "hidden"} if "qwen" in MODEL else {}), "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": question}]}]},
            timeout=8)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": API_KEY, "anthropic-version": "2023-06-01"},
        json={"model": MODEL, "max_tokens": 200, "system": SYSTEM, "messages": [
            {"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                {"type": "text", "text": question}]}]},
        timeout=8)
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json()["content"]).strip()


@app.post("/v1/describe")
def describe():
    if ACCESS_CODE and request.headers.get("X-Access-Code", "").strip() != ACCESS_CODE:
        return err("unauthorized", "That access code was not accepted. Please check it and try again.", 401)
    f = request.files.get("image")
    if not f:
        return err("no_image", "I did not get a picture. Please try again.", 400)
    question = (request.form.get("question") or "What is in front of me?")[:500]
    try:
        b64 = clean_image(f.read())
    except (UnidentifiedImageError, OSError):
        return err("bad_image", "That picture could not be read. Please try again.", 400)
    t0 = time.time()
    try:
        text = call_vision(b64, question)
    except requests.RequestException:
        log.exception("vision_failed rid=%s", g.rid)
        return err("vision_unavailable", "I cannot see clearly right now. Please be careful and try again.", 503)
    log.info("describe rid=%s prompt=%s model=%s ms=%d", g.rid, PROMPT_VERSION, MODEL, (time.time() - t0) * 1000)
    return jsonify(text=text, request_id=g.rid)


@app.get("/")
def index():
    # Works whether the page is named index.html or "index (4).html", in the repo root or in static/
    for folder in (BASE / "static", BASE):
        exact = folder / "index.html"
        matches = [exact] if exact.exists() else sorted(folder.glob("index*.html"))
        if matches:
            return send_from_directory(folder, matches[0].name)
    return "index.html not found in the repository", 404


@app.get("/manifest.webmanifest")
def manifest():
    return send_from_directory(BASE, "manifest.webmanifest", mimetype="application/manifest+json")


@app.get("/icon.svg")
def icon():
    return send_from_directory(BASE, "icon.svg", mimetype="image/svg+xml")


@app.get("/sw.js")
def sw():
    return Response(SW_JS, mimetype="application/javascript", headers={"Cache-Control": "no-cache"})
    
