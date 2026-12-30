"""
NoteSpeak - run it on your own computer.

Run:   python app.py      (opens http://127.0.0.1:8000 in your browser)

The whole app is the website in the "docs" folder. The model runs inside the browser,
so the same folder also works on GitHub Pages with no server at all.
This small server only (1) serves that folder and (2) saves your own training photos.
"""
import base64
import mimetypes
import pathlib
import threading
import time
import webbrowser

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = pathlib.Path(__file__).parent
MY_PHOTOS = ROOT / "my_photos"
VALUES = ["10", "20", "50", "100", "500", "1000", "5000"]
CLASSES = [f"{v}_{side}" for v in VALUES for side in ("front", "back")] + ["none"]

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")
app = FastAPI(title="NoteSpeak")


class Photo(BaseModel):
    image: str
    label: str


@app.get("/api/info")
def info():
    return {"collect": True}


@app.post("/api/collect")
def collect(photo: Photo):
    """Save one of YOUR OWN labelled photos for retraining. Kept only on this computer."""
    if photo.label not in CLASSES:
        raise HTTPException(400, "Unknown label")
    if len(photo.image) > 8_000_000:
        raise HTTPException(413, "Image too large")
    try:
        raw = base64.b64decode(photo.image.split(",", 1)[-1], validate=True)
    except Exception:
        raise HTTPException(400, "Could not read the image")
    if raw[:3] != b"\xff\xd8\xff":
        raise HTTPException(400, "Only JPEG photos are accepted")
    folder = MY_PHOTOS / photo.label
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{int(time.time() * 1000)}.jpg").write_bytes(raw)
    return {"saved": True, "count": len(list(folder.glob("*.jpg")))}


app.mount("/", StaticFiles(directory=ROOT / "docs", html=True), name="site")

if __name__ == "__main__":
    url = "http://127.0.0.1:8000"
    print(f"\nNoteSpeak is running. Open {url}  (press Ctrl+C here to stop)\n")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")   # this computer only
