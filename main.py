"""
main.py - FastAPI web application for RagaPlayer.
Serves login.html, index.html, API endpoints for prompt generation, static audio clips,
and authentication & accounts management.
"""

import os
import sqlite3
import secrets
from typing import Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel

from contextlib import asynccontextmanager

from raga_core import (
    handle_prompt,
    SUPPORTED_RAGAS,
    ALL_CANONICAL_EMOTIONS,
    RAGA_SYNONYMS,
    RAGA_DISPLAY_NAMES
)
from db import (
    init_db,
    validate_credentials,
    create_user,
    get_user_by_username,
    verify_password,
    add_favorite,
    get_favorites,
    get_favorite_by_id,
    delete_favorite,
    add_history,
    get_history
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title="RagaPlayer - Classical Indian Music Retrieval Player", lifespan=lifespan)

# Session secret from environment variable or securely generated random secret
SECRET_KEY = os.environ.get("RAGA_SECRET") or secrets.token_hex(32)
app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    session_cookie="raga_session",
    same_site="lax",
    https_only=False,
)

# Mount dataset_clips directory for streaming/playback
CLIPS_DIR = "dataset_clips"
if not os.path.exists(CLIPS_DIR):
    os.makedirs(CLIPS_DIR, exist_ok=True)
app.mount("/dataset_clips", StaticFiles(directory=CLIPS_DIR), name="dataset_clips")


# --- Request Models ---

class PromptRequest(BaseModel):
    prompt: str

class AuthRequest(BaseModel):
    username: str
    password: str

class FavoriteRequest(BaseModel):
    prompt: str
    raga: str
    emotion: str


# --- Page Routes ---

@app.get("/")
def get_root():
    """
    If landing.html exists, serve it at '/';
    otherwise redirect to '/login'.
    """
    if os.path.exists("landing.html"):
        return FileResponse("landing.html")
    return RedirectResponse(url="/login", status_code=302)

@app.get("/login")
def get_login():
    """Serves the login page."""
    if not os.path.exists("login.html"):
        raise HTTPException(status_code=404, detail="login.html not found")
    return FileResponse("login.html")

@app.get("/app")
def get_app():
    """Serves the music player application."""
    if not os.path.exists("index.html"):
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse("index.html")


# --- Accounts & Auth API Routes ---

@app.post("/api/signup")
def signup(req: AuthRequest, request: Request):
    """Creates a new user, signs them in, and returns username."""
    err = validate_credentials(req.username, req.password)
    if err:
        raise HTTPException(status_code=400, detail=err)

    try:
        user = create_user(req.username, req.password)
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Username already taken")

    request.session["user_id"] = user["id"]
    request.session["username"] = user["username"]
    return {"username": user["username"]}

@app.post("/api/login")
def login(req: AuthRequest, request: Request):
    """Authenticates existing user credentials, signs them in, and returns username."""
    user = get_user_by_username(req.username)
    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Wrong username or password")

    request.session["user_id"] = user["id"]
    request.session["username"] = user["username"]
    return {"username": user["username"]}

@app.post("/api/logout")
def logout(request: Request):
    """Clears the session cookie."""
    request.session.clear()
    return {"detail": "Logged out successfully"}

@app.get("/api/me")
def get_me(request: Request):
    """Returns current logged-in username or 401 if not authenticated."""
    username = request.session.get("username")
    user_id = request.session.get("user_id")
    if not user_id or not username:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {"username": username}

@app.get("/api/favorites")
def list_favorites(request: Request):
    """Returns list of favorites for the logged-in user."""
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return get_favorites(user_id)

@app.post("/api/favorites")
def create_favorite(req: FavoriteRequest, request: Request):
    """Saves a new favorite for the logged-in user."""
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    fav = add_favorite(user_id, req.prompt, req.raga, req.emotion)
    return fav

@app.delete("/api/favorites/{id}")
def remove_favorite(id: int, request: Request):
    """Deletes a favorite owned by the logged-in user."""
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    fav = get_favorite_by_id(id)
    if not fav:
        raise HTTPException(status_code=404, detail="Favorite not found")
    if fav["user_id"] != user_id:
        raise HTTPException(status_code=403, detail="Forbidden: You cannot delete another user's favorite")
    delete_favorite(id, user_id)
    return {"detail": "Favorite deleted"}

@app.get("/api/history")
def list_history(request: Request):
    """Returns the logged-in user's last 50 entries."""
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return get_history(user_id, limit=50)


# --- Core Raga Retrieval API Routes ---

@app.get("/api/ragas")
def get_ragas():
    """Returns the list of supported ragas, their emotions, and recognized aliases."""
    return {
        "ragas": {
            raga: {
                "name": RAGA_DISPLAY_NAMES.get(raga, raga.title()),
                "emotions": emotions,
                "aliases": RAGA_SYNONYMS.get(raga, [raga])
            }
            for raga, emotions in SUPPORTED_RAGAS.items()
        },
        "canonical_emotions": ALL_CANONICAL_EMOTIONS
    }

@app.post("/api/generate")
def generate_clip(req: PromptRequest, request: Request = None):
    """
    Parses user prompt, resolves raga, start emotion, target emotion,
    and returns matching real audio clip metadata and URL.
    Records history for logged-in users while working transparently for guests.
    """
    prompt = req.prompt.strip()
    if not prompt:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "prompt": prompt,
                "detected_raga": None,
                "raga_display": None,
                "start_emotion": None,
                "target_emotion": None,
                "audio_url": None,
                "clip_file": None,
                "duration": None,
                "tempo": None,
                "energy": None,
                "is_real_recording": False,
                "message": "Prompt cannot be empty. Please enter a request (e.g. 'I am stressed, play raga Yaman to feel calm')."
            }
        )

    result = handle_prompt(prompt)

    if result["success"] and result.get("clip"):
        clip = result["clip"]
        audio_url = clip.get("audio_url") or ("/" + clip["clip_file"].lstrip("/"))
        raga_id = result["detected_raga"]
        raga_display = RAGA_DISPLAY_NAMES.get(raga_id, str(raga_id).title())

        # If user is logged in, record to history without altering response
        if request is not None:
            try:
                user_id = request.session.get("user_id")
                if user_id:
                    target_emotion = result.get("target_emotion") or result.get("start_emotion") or ""
                    add_history(user_id, prompt, raga_display, str(target_emotion))
            except Exception:
                pass

        return {
            "success": True,
            "prompt": prompt,
            "detected_raga": raga_id,
            "raga_display": raga_display,
            "start_emotion": result["start_emotion"],
            "target_emotion": result["target_emotion"],
            "group": clip.get("group", "all"),
            "audio_url": audio_url,
            "clip_file": clip["clip_file"],
            "duration": clip["duration"],
            "tempo": clip["tempo"],
            "energy": clip["energy"],
            "is_real_recording": True,
            "message": result["message"]
        }
    else:
        raga_id = result.get("detected_raga")
        raga_display = RAGA_DISPLAY_NAMES.get(raga_id, str(raga_id).title()) if raga_id else None
        return {
            "success": False,
            "prompt": prompt,
            "detected_raga": raga_id,
            "raga_display": raga_display,
            "start_emotion": result.get("start_emotion"),
            "target_emotion": result.get("target_emotion"),
            "group": None,
            "audio_url": None,
            "clip_file": None,
            "duration": None,
            "tempo": None,
            "energy": None,
            "is_real_recording": False,
            "message": result["message"]
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
