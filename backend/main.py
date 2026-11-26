from pathlib import Path
import shutil
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from predict import MODEL_CONFIG, model_info, predict_file
from preprocess import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

app = FastAPI(title="DeepShield - Deepfake Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_FOLDER = Path(__file__).resolve().parent / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)
SAMPLES_FOLDER = Path(__file__).resolve().parent / "samples"
SAMPLES_FOLDER.mkdir(exist_ok=True)
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | AUDIO_EXTENSIONS

# Demo files named <type>_<real|fake>_<anything>.<ext>, served for one-click testing
app.mount("/samples/files", StaticFiles(directory=SAMPLES_FOLDER), name="samples")


@app.get("/samples")
def samples():
    items = []
    for path in sorted(SAMPLES_FOLDER.iterdir()):
        parts = path.stem.split("_")
        if path.suffix.lower() in ALLOWED_EXTENSIONS and len(parts) >= 2 and parts[1] in ("real", "fake"):
            items.append({"name": path.name, "type": parts[0], "label": parts[1],
                          "url": f"/samples/files/{path.name}"})
    return items


@app.get("/api")
def home():
    return {"message": "DeepShield API is running", "docs": "/docs"}


@app.get("/health")
def health():
    """Which models are loaded and their stored held-out metrics."""
    return {
        "status": "ok",
        "models": {file_type: model_info(file_type) for file_type in MODEL_CONFIG},
        "extensions": sorted(ALLOWED_EXTENSIONS),
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    # Plain `def`: FastAPI runs it in a worker thread, so a long video does not block the server.
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file was selected")

    extension = Path(file.filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {extension or 'unknown'}")

    saved_file_path = UPLOAD_FOLDER / f"{uuid.uuid4()}{extension}"
    try:
        with saved_file_path.open("wb") as output_file:
            shutil.copyfileobj(file.file, output_file)
        return {"filename": file.filename, **predict_file(str(saved_file_path))}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {error}")
    finally:
        file.file.close()
        saved_file_path.unlink(missing_ok=True)


# Production: serve the built React app (frontend/dist, or ./static inside the Docker image) at "/".
# Mounted last so the API routes above take precedence.
for _static in (Path(__file__).resolve().parent / "static",
                Path(__file__).resolve().parent.parent / "frontend" / "dist"):
    if (_static / "index.html").exists():
        app.mount("/", StaticFiles(directory=_static, html=True), name="frontend")
        break
