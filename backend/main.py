
from pathlib import Path
import sys
import tempfile
import shutil
import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

sys.path.insert(0, str(SRC / "wavlm"))
sys.path.insert(0, str(SRC / "video"))
sys.path.insert(0, str(SRC / "fusion"))

# --------------------------------------------------
# DETECTOR IMPORTS
# --------------------------------------------------

from predict_audio import AudioDetector
from predict_video import predict_video
from multimodal_detector import MultimodalDetector

# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="FakeFinder AI API",
    description="Audio and video deepfake detection API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fakefinder")

# --------------------------------------------------
# MODEL INSTANCES
# --------------------------------------------------

audio_detector = None
multimodal_detector = None


def get_audio_detector():
    global audio_detector

    if audio_detector is None:
        audio_detector = AudioDetector()

    return audio_detector


def get_multimodal_detector():
    global multimodal_detector

    if multimodal_detector is None:
        multimodal_detector = MultimodalDetector()

    return multimodal_detector


# --------------------------------------------------
# TEMPORARY FILE HANDLING
# --------------------------------------------------

def save_upload(upload: UploadFile, allowed_extensions):
    suffix = Path(upload.filename or "").suffix.lower()

    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format."
        )

    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    )

    try:
        shutil.copyfileobj(upload.file, temp_file)
        temp_file.close()

        if Path(temp_file.name).stat().st_size == 0:
            Path(temp_file.name).unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        return Path(temp_file.name)

    except Exception:
        temp_file.close()
        Path(temp_file.name).unlink(missing_ok=True)
        raise


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "project": "FakeFinder AI",
        "status": "running",
        "message": "Deepfake Detection API is ready"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "audio_detector": "available",
        "video_detector": "available",
        "multimodal_detector": "available"
    }


# --------------------------------------------------
# AUDIO ANALYSIS
# --------------------------------------------------

@app.post("/analyze/audio")
def analyze_audio(file: UploadFile = File(...)):

    path = None

    try:
        path = save_upload(
            file,
            {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
        )

        detector = get_audio_detector()
        result = detector.predict(path)

        return {
            "success": True,
            "modality": "audio",
            "result": result
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Audio analysis failed")
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    finally:
        if path:
            path.unlink(missing_ok=True)
        file.file.close()


# --------------------------------------------------
# VIDEO ANALYSIS
# --------------------------------------------------

@app.post("/analyze/video")
def analyze_video(file: UploadFile = File(...)):

    path = None

    try:
        path = save_upload(file, {".mp4", ".avi", ".mov", ".mkv"})

        result = predict_video(path)

        return {
            "success": True,
            "modality": "video",
            "result": result
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Video analysis failed")
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    finally:
        if path:
            path.unlink(missing_ok=True)
        file.file.close()


# --------------------------------------------------
# MULTIMODAL ANALYSIS
# --------------------------------------------------

@app.post("/analyze/multimodal")
def analyze_multimodal(file: UploadFile = File(...)):

    path = None

    try:
        path = save_upload(file, {".mp4", ".avi", ".mov", ".mkv"})

        detector = get_multimodal_detector()
        result = detector.predict(path)

        return {
            "success": True,
            "modality": "multimodal",
            "result": result,
            "disclaimer": (
                "Fusion is experimental and is not a calibrated "
                "probability or definitive proof of manipulation."
            )
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Multimodal analysis failed")
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    finally:
        if path:
            path.unlink(missing_ok=True)
        file.file.close()
