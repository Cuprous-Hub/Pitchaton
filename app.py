import base64, collections, io, logging, os, threading, time, uuid
import requests
from flask import Flask, g, jsonify, request
from PIL import Image, UnidentifiedImageError

PROVIDER = os.getenv("VISION_PROVIDER", "anthropic")  # anthropic | groq
MODEL = os.getenv("VISION_MODEL_ID", "claude-sonnet-5-5")
API_KEY = os.environ["VISION_API_KEY"]  # fail fast if missing
ACCESS_CODE = os.getenv("ACCESS_CODE", "")  # optional shared code for the pilot
PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "6"))
PER_DAY = int(os.getenv("RATE_LIMIT_PER_DAY", "150"))
PROMPT_VERSION = "describe_v1"
SYSTEM = (
    "You are Iris, the eyes of a blind person in Nigeria. Reply in at most three short "
    "sentences written to be spoken aloud. Say what is directly ahead first, then left or "
    "right, using words like 'slightly left'. Mention people, vehicles (danfo, okada, cars), "
    "poles, open drains, steps, doors, signs and readable text. Answer the user's question "
    "if they asked one. If unsure, say 'I'm not sure'. Never say a path is safe or clear."
)

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 400 * 1024
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("iris")
hits, lock = collections.defaultdict(collections.deque), threading.Lock()


def err(code, message, status):
    return jsonify(code=code, message=message, request_id=g.rid), status


@app.before_request
def start():
    g.rid = uuid.uuid4().hex[:12]


@app.get("/healthz")
def healthz():
    return "ok"


def limited(ip):
    now = time.time()
    with lock:
        q = hits[ip]
        while q and now - q[0] > 86400:
            q.popleft()
        if len(q) >= PER_DAY or sum(1 for t in q if now - t < 60) >= PER_MIN:
            return True
        q.append(now)
    return False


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
            json={"model": MODEL, "max_tokens": 200, "messages": [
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
    if ACCESS_CODE and request.headers.get("X-Access-Code") != ACCESS_CODE:
        return err("unauthorized", "Please enter your access code.", 401)
    ip = (request.headers.get("X-Forwarded-For") or request.remote_addr or "").split(",")[0].strip()
    if limited(ip):
        return err("rate_limited", "Too many requests. Please wait a moment and try again.", 429)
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
    return app.send_static_file("index.html")
