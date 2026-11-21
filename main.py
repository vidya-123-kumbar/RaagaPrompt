"""
main.py - FastAPI web application for RagaPlayer.
Serves index.html, API endpoints for prompt generation, and static audio clips.
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from raga_core import (
    handle_prompt,
    SUPPORTED_RAGAS,
    ALL_CANONICAL_EMOTIONS,
    RAGA_SYNONYMS,
    RAGA_DISPLAY_NAMES
)

app = FastAPI(title="RagaPlayer - Classical Indian Music Retrieval Player")

# Mount dataset_clips directory for streaming/playback
CLIPS_DIR = "dataset_clips"
if not os.path.exists(CLIPS_DIR):
    os.makedirs(CLIPS_DIR, exist_ok=True)
app.mount("/dataset_clips", StaticFiles(directory=CLIPS_DIR), name="dataset_clips")

# Mount generated_cache directory for synthesized tunes
CACHE_DIR = "generated_cache"
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR, exist_ok=True)
app.mount("/generated", StaticFiles(directory=CACHE_DIR), name="generated")

class PromptRequest(BaseModel):
    prompt: str

@app.get("/")
def get_index():
    """Serves the main HTML interface."""
    if not os.path.exists("index.html"):
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse("index.html")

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
def generate_clip(req: PromptRequest):
    """
    Parses user prompt, resolves raga, start emotion, target emotion,
    and returns matching real audio clip metadata and URL.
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
        return {
            "success": True,
            "prompt": prompt,
            "detected_raga": raga_id,
            "raga_display": RAGA_DISPLAY_NAMES.get(raga_id, str(raga_id).title()),
            "start_emotion": result["start_emotion"],
            "target_emotion": result["target_emotion"],
            "group": clip.get("group", "all"),
            "audio_url": audio_url,
            "clip_file": clip["clip_file"],
            "duration": clip["duration"],
            "tempo": clip["tempo"],
            "energy": clip["energy"],
            "is_real_recording": not clip.get("is_generated", False),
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
