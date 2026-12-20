"""FastAPI app: sessions, file uploads, and chat."""
import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .rag import LANGUAGES, Engine, Session, UserError

log = logging.getLogger("uvicorn.error")
STATIC = Path(__file__).resolve().parent.parent / "static"


def env_int(name, default):
    return int(os.getenv(name) or default)


MAX_FILE_MB = 20  # Also hardcoded in static/app.js and static/index.html
MAX_FILES = env_int("MAX_FILES", 10)
MAX_SESSIONS = env_int("MAX_SESSIONS", 40)
SESSION_MINUTES = env_int("SESSION_MINUTES", 60)
# Limits that protect the OpenAI budget, since the site is public
QUESTIONS_PER_HOUR = env_int("QUESTIONS_PER_HOUR", 40)  # Per visitor
QUESTIONS_PER_DAY = env_int("QUESTIONS_PER_DAY", 300)  # Whole site
UPLOADS_PER_HOUR = env_int("UPLOADS_PER_HOUR", 40)
UPLOADS_PER_DAY = env_int("UPLOADS_PER_DAY", 300)

sessions: dict[str, Session] = {}
sessions_lock = threading.Lock()
hits: dict[tuple, deque] = defaultdict(deque)
hits_lock = threading.Lock()


def take(checks):
    """Record the request if it is within every limit, otherwise reject it."""
    now = time.time()
    with hits_lock:
        for key, limit, window, message in checks:
            q = hits[key]
            while q and q[0] < now - window:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(429, message)
        for key, *_ in checks:
            hits[key].append(now)


def limit(kind, request, per_hour, per_day):
    ip = request.client.host if request.client else "?"
    take([
        ((kind, ip), per_hour, 3600, "You've reached the hourly limit. Try again later."),
        ((kind, "all"), per_day, 86400, "The site has reached its daily limit. Try again tomorrow."),
    ])


def cleanup():
    while True:
        time.sleep(60)
        cutoff = time.time() - SESSION_MINUTES * 60
        with sessions_lock:
            old = [sessions.pop(i) for i, s in list(sessions.items()) if s.last_used < cutoff]
        for s in old:
            s.close()
        with hits_lock:
            for key in [k for k, q in hits.items() if not q or q[-1] < time.time() - 86400]:
                del hits[key]


@asynccontextmanager
async def lifespan(app):
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in the .env file or in your hosting settings")
    if not hasattr(app.state, "engine"):
        app.state.engine = Engine()
    threading.Thread(target=cleanup, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "Content-Length is required."}, 411)
        if int(length) > MAX_FILE_MB * 1024 * 1024 + 10_000:
            return JSONResponse({"detail": f"This file is larger than {MAX_FILE_MB} MB."}, 413)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "object-src 'none'; base-uri 'none'")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api") else "no-cache"
    return response


def get_session(session_id) -> Session:
    with sessions_lock:
        s = sessions.get(session_id or "")
    if not s:
        raise HTTPException(410, "Your session has ended, so your files were removed. Upload them again.")
    s.last_used = time.time()
    return s


@app.post("/api/session")
def create_session(request: Request):
    limit("session", request, 60, 5000)
    s = Session(request.app.state.engine)
    evicted = None
    with sessions_lock:
        if len(sessions) >= MAX_SESSIONS:  # Evict the least recently used session to limit memory
            evicted = sessions.pop(min(sessions, key=lambda i: sessions[i].last_used))
        sessions[s.id] = s
    if evicted:
        evicted.close()
    return {"id": s.id}


@app.delete("/api/session")
def end_session(x_session_id: str = Header("")):
    with sessions_lock:
        s = sessions.pop(x_session_id, None)
    if s:
        s.close()
    return {"ok": True}


@app.post("/api/files")
def upload(request: Request, file: UploadFile = File(), language: str = Form(), x_session_id: str = Header("")):
    s = get_session(x_session_id)
    name = os.path.basename((file.filename or "").replace("\\", "/")).replace("[", "(").replace("]", ")")[:150]
    if not name.lower().endswith((".pdf", ".txt")):
        raise HTTPException(415, "Only PDF and TXT files are supported.")
    if language not in LANGUAGES:
        raise HTTPException(422, "Choose Arabic or English.")
    if len(s.files) >= MAX_FILES:
        raise HTTPException(409, f"You can upload up to {MAX_FILES} files. Delete one first.")
    limit("upload", request, UPLOADS_PER_HOUR, UPLOADS_PER_DAY)
    data = file.file.read(MAX_FILE_MB * 1024 * 1024 + 1)
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"This file is larger than {MAX_FILE_MB} MB.")
    try:
        return s.add_file(data, name, language)
    except UserError as e:
        raise HTTPException(422, str(e))
    except Exception:
        log.exception("upload failed")
        raise HTTPException(502, "The file couldn't be processed. Try again.")


@app.delete("/api/files/{file_id}")
def delete_file(file_id: str, x_session_id: str = Header("")):
    get_session(x_session_id).remove_file(file_id)
    return {"ok": True}


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.post("/api/chat")
def chat(body: Question, request: Request, x_session_id: str = Header("")):
    s = get_session(x_session_id)
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Write a question first.")
    if not s.files:
        raise HTTPException(409, "Upload a file first.")
    limit("chat", request, QUESTIONS_PER_HOUR, QUESTIONS_PER_DAY)

    def stream():
        try:
            for event in s.ask(question):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception:
            log.exception("chat failed")
            yield json.dumps({"type": "error", "text": "The answer couldn't be completed. Try again."}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
