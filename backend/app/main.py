
"""A.U.D.I.O local FastAPI inference service."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import soundfile as sf
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from pydantic import BaseModel
from dotenv import load_dotenv

from inference.predict import LocalVoicePredictor
from training.audio_preprocessing import (
    AudioProcessingError,
    process_audio_file,
)

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

HISTORY_DB = ROOT / "data" / "analysis_history.sqlite3"

FORMATS = {
    ".m4a", ".wav", ".wave", ".flac",
    ".mp3", ".ogg", ".aiff", ".aif"
}

ALLOWED_CONTAINERS = {
    ".m4a": {"mov", "mp4", "m4a", "3gp", "3g2", "mj2"},
    ".wav": {"wav"},
    ".wave": {"wav"},
    ".flac": {"flac"},
    ".mp3": {"mp3"},
    ".ogg": {"ogg"},
    ".aiff": {"aiff", "aif"},
    ".aif": {"aiff", "aif"},
}

MIME_BY_SUFFIX = {
    ".m4a": {
        "audio/mp4", "audio/x-m4a", "audio/m4a",
        "application/octet-stream"
    },
    ".wav": {
        "audio/wav", "audio/x-wav", "audio/wave",
        "application/octet-stream"
    },
    ".wave": {
        "audio/wav", "audio/x-wav", "audio/wave",
        "application/octet-stream"
    },
    ".flac": {
        "audio/flac", "audio/x-flac",
        "application/octet-stream"
    },
    ".mp3": {
        "audio/mpeg", "audio/mp3",
        "application/octet-stream"
    },
    ".ogg": {
        "audio/ogg", "application/ogg",
        "application/octet-stream"
    },
    ".aiff": {
        "audio/aiff", "audio/x-aiff",
        "application/octet-stream"
    },
    ".aif": {
        "audio/aiff", "audio/x-aiff",
        "application/octet-stream"
    },
}


# ---------------- HISTORY STORAGE ----------------

def initialize_history() -> None:
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(HISTORY_DB) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                source_name TEXT,
                classification TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL,
                explanation TEXT
            )
        """)
        connection.commit()


def save_analysis(result: dict[str, Any]) -> None:
    detection = result.get("detection", {})
    metadata = result.get("audio_metadata", {})

    authenticity = detection.get("authenticity", "UNKNOWN")

    classification_map = {
        "BONA_FIDE": "bona_fide",
        "SPOOF": "spoof",
        "UNKNOWN": "unknown",
    }

    classification = classification_map.get(
        authenticity, "unknown"
    )

    record_id = result.get("request_id", str(uuid.uuid4()))
    created_at = datetime.now(timezone.utc).isoformat()
    source_name = metadata.get("filename", "Microphone recording")

    confidence = detection.get("confidence")
    explanation = detection.get("explanation", "")

    with sqlite3.connect(HISTORY_DB, timeout=30) as connection:
        connection.execute("""
            INSERT OR REPLACE INTO analyses
            (id, created_at, source_name, classification,
             status, confidence, explanation)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            record_id,
            created_at,
            source_name,
            classification,
            "completed",
            confidence,
            explanation,
        ))
        connection.commit()


def get_history() -> list[dict[str, Any]]:
    with sqlite3.connect(HISTORY_DB, timeout=30) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT id, created_at, source_name, classification,
                   status, confidence, explanation
            FROM analyses
            ORDER BY created_at DESC
        """).fetchall()

        items = []

        for row in rows:
            item = dict(row)

            if item["classification"] == "spoof":
                item["risk_level"] = "RISK DETECTED"
            elif item["classification"] == "bona_fide":
                item["risk_level"] = "NO RISK"
            else:
                item["risk_level"] = "unavailable"

            items.append(item)

        return items

# ---------------- MODEL SETUP ----------------

def _checkpoint_path() -> Path:
    configured = os.getenv("SONARA_CHECKPOINT_PATH")

    return Path(configured).expanduser() if configured else (
        ROOT / "checkpoints" / "best.pt"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = None
    app.state.model_error = None
    app.state.predictor_lock = threading.Lock()

    initialize_history()

    checkpoint = _checkpoint_path()

    try:
        app.state.predictor = LocalVoicePredictor(
            checkpoint,
            os.getenv("SONARA_DEVICE", "auto")
        )

        app.state.checkpoint_sha256 = hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest()

    except Exception as exc:
        app.state.model_error = (
            f"Model unavailable ({type(exc).__name__}). "
            "Configure a valid SONARA_CHECKPOINT_PATH."
        )
        app.state.checkpoint_sha256 = None

    yield


app = FastAPI(
    title="A.U.D.I.O Inference API",
    version="1.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    message: str
    context: dict[str, Any] | None = None


# ---------------- AI ASSISTANT ----------------

@app.post("/api/v1/chat")
def chat(request: ChatRequest) -> dict[str, str]:
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Groq API key is not configured."
        )

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    try:
        client = Groq(api_key=api_key)

        project_instructions = """
You are the AI Assistant inside A.U.D.I.O.,
an AI voice spoof detection project.

A.U.D.I.O. means:
AI-Driven Uncertainty and Detection for Impersonation Overwatch.

PROJECT TECHNOLOGY:
- Python backend using FastAPI.
- React and TypeScript frontend.
- Audio processing using Librosa and the project's preprocessing pipeline.
- Audio is prepared as 16 kHz mono.
- LFCC features are extracted.
- A trained PyTorch CNN classifies audio as BONA_FIDE or SPOOF.
- The model uses 40 LFCC coefficients.
- Audio is analyzed in segments/windows.
- Results include bona fide and spoof scores.

YOUR BEHAVIOUR:
- Explain the project clearly to beginners.
- Explain CNN, LFCC, audio processing and model confidence.
- Explain the latest analysis result when asked.
- Never invent accuracy, ROC-AUC, EER or other evaluation metrics.
- Never invent analysis results or project features.
- Do not claim to listen to or independently inspect uploaded audio.
- Explain that this is an experimental model.
- Explain that confidence scores are model estimates,
  not calibrated probabilities or proof of identity.
- Keep answers clear and concise.
"""

        messages = [
            {
                "role": "system",
                "content": project_instructions
            }
        ]

        if request.context:
            messages.append({
                "role": "system",
                "content": "Latest project analysis context: "
                + json.dumps(
                    request.context,
                    ensure_ascii=False
                )
            })

        messages.append({
            "role": "user",
            "content": request.message
        })

        completion = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            max_tokens=600
        )

        answer = completion.choices[0].message.content

        return {
            "answer": answer or "I couldn't generate a response."
        }

    except Exception as exc:
        print("GROQ CHAT ERROR:", repr(exc))

        raise HTTPException(
            status_code=502,
            detail=f"AI assistant request failed ({type(exc).__name__})."
        ) from exc


# ---------------- CORS ----------------

origins = [
    item.strip()
    for item in os.getenv(
        "SONARA_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:5174,http://127.0.0.1:5174,"
        "http://localhost:5175,http://127.0.0.1:5175"
    ).split(",")
    if item.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://localhost:5173",
        "https://audio-voice-spoof-detection-final.vercel.app",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------- HEALTH API ----------------

@app.get("/api/health")
def health() -> dict[str, Any]:
    predictor = app.state.predictor
    model = None

    if predictor:
        model = {
            "name": "LFCCCNNDetector",
            "version": f"checkpoint-epoch-{predictor.checkpoint_epoch}",
            "checkpoint_sha256": app.state.checkpoint_sha256,
        }

    return {
        "status": "online",
        "model_loaded": predictor is not None,
        "device": str(predictor.device) if predictor else None,
        "model": model,
        "error": app.state.model_error,
    }


# ---------------- HISTORY API ----------------

@app.get("/api/v1/analyses")
def analysis_history() -> dict[str, Any]:
    try:
        return {"items": get_history()}

    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve analysis history."
        ) from exc


# ---------------- AUDIO INFERENCE ----------------

def _run_process(
    command: list[str]
) -> subprocess.CompletedProcess[str]:

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )

    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(
            "Audio decoding failed. Ensure FFmpeg is installed "
            "and the audio codec is supported."
        ) from exc

    if result.returncode:
        raise ValueError(
            "Audio is corrupted or uses an unsupported codec."
        )

    return result


def _analyze_bytes(
    data: bytes,
    filename: str,
    content_type: str,
) -> dict[str, Any]:

    suffix = Path(filename).suffix.lower()

    if suffix not in FORMATS:
        raise ValueError(
            "Unsupported audio format. Use M4A, WAV, FLAC, MP3, OGG, or AIFF."
        )

    mime = (
        (content_type or "application/octet-stream")
        .split(";", 1)[0]
        .strip()
        .lower()
    )

    if mime not in MIME_BY_SUFFIX[suffix]:
        raise ValueError(
            "File extension and audio MIME type do not match."
        )

    if not data:
        raise ValueError("Audio file is empty.")

    with tempfile.TemporaryDirectory(
        prefix="sonara-"
    ) as directory:

        source = Path(directory) / f"original{suffix}"
        converted = Path(directory) / "prepared.wav"

        source.write_bytes(data)

        soundfile_formats = {
            ".wav": "WAV",
            ".wave": "WAV",
            ".flac": "FLAC",
            ".ogg": "OGG",
            ".aiff": "AIFF",
            ".aif": "AIFF",
        }

        if suffix in soundfile_formats:
            try:
                info = sf.info(str(source))
                detected_format = info.format.upper()

                if detected_format != soundfile_formats[suffix]:
                    raise ValueError(
                        "File extension does not match its detected audio content."
                    )

                duration = float(info.duration)
                sample_rate = int(info.samplerate)
                channels = int(info.channels)

            except (RuntimeError, OSError, TypeError) as exc:
                raise ValueError(
                    "The file does not contain a readable audio stream."
                ) from exc

            if duration <= 0 or duration > 60 * 60:
                raise ValueError(
                    "Audio duration must be greater than zero "
                    "and no more than one hour."
                )

            if sample_rate <= 0 or channels <= 0:
                raise ValueError(
                    "Invalid audio stream information."
                )

            audio_to_process = source

        else:
            ffmpeg = (
                os.getenv("FFMPEG_BINARY")
                or shutil.which("ffmpeg")
            )

            ffprobe = (
                os.getenv("FFPROBE_BINARY")
                or shutil.which("ffprobe")
            )

            if not ffmpeg or not ffprobe:
                raise ValueError(
                    "FFmpeg and ffprobe are required for MP3 and M4A files."
                )

            probe = _run_process([
                ffprobe,
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries",
                "format=format_name,duration:stream=sample_rate,channels",
                "-of", "json",
                str(source),
            ])

            try:
                metadata = json.loads(probe.stdout)

                fmt = set(
                    metadata["format"]["format_name"].split(",")
                )

                stream = metadata["streams"][0]

                duration = float(
                    metadata["format"]["duration"]
                )

                sample_rate = int(stream["sample_rate"])
                channels = int(stream["channels"])

            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                json.JSONDecodeError
            ) as exc:
                raise ValueError(
                    "The file does not contain a readable audio stream."
                ) from exc

            if not fmt.intersection(ALLOWED_CONTAINERS[suffix]):
                raise ValueError(
                    "File extension does not match its detected audio content."
                )

            if duration <= 0 or duration > 60 * 60:
                raise ValueError(
                    "Audio duration must be greater than zero "
                    "and no more than one hour."
                )

            _run_process([
                ffmpeg,
                "-nostdin", "-v", "error",
                "-i", str(source),
                "-map", "0:a:0",
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                "-f", "wav",
                str(converted),
            ])

            audio_to_process = converted

        predictor = app.state.predictor

        if predictor is None:
            raise ValueError("Inference model is not loaded.")

        windows, _ = process_audio_file(
            audio_to_process,
            predictor.preprocessing
        )

        if len(windows) == 0:
            raise ValueError(
                "No usable audio windows were produced."
            )

        predictions = [
            predictor.predict_window(window)
            for window in windows
        ]

        window_spoof_scores = np.asarray(
            [
                float(item["spoof_score"])
                for item in predictions
            ],
            dtype=np.float32,
        )

        if len(window_spoof_scores) >= 3:
            consecutive_scores = np.convolve(
                window_spoof_scores,
                np.ones(3, dtype=np.float32) / 3.0,
                mode="valid",
            )

            spoof = float(np.max(consecutive_scores))

        else:
            spoof = float(np.mean(window_spoof_scores))

        # Keep the model score inside the valid range.
        spoof = float(np.clip(spoof, 0.0, 1.0))
        bona_fide = 1.0 - spoof

        # Binary classification:
        # SPOOF = AI-generated / spoof prediction
        # BONA_FIDE = human / genuine prediction
        if spoof >= 0.5:
            classification = "SPOOF"
        else:
            classification = "BONA_FIDE"

        request_id = str(uuid.uuid4())

        provenance = {
            "model_name": "LFCCCNNDetector",
            "model_version": (
                f"checkpoint-epoch-{predictor.checkpoint_epoch}"
            ),
            "checkpoint_sha256": app.state.checkpoint_sha256,
            "inference_id": request_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": "local_fastapi_checkpoint",
            "device": str(predictor.device),
            "class_mapping": {
                "bona_fide": 0,
                "spoof": 1
            },
            "score_aggregation": (
                "max_three_consecutive_window_mean"
            ),
            "evaluation_status": "independent_test_pending",
        }

        return {
            "request_id": request_id,
            "status": "completed",
            "classification": classification,
            "bona_fide_score": bona_fide,
            "spoof_score": spoof,
            "model_status": "available",
            "model_version": provenance["model_version"],
            "processing_time_ms": sum(
                x["inference_latency_ms"]
                for x in predictions
            ),
            "audio_metadata": {
                "filename": Path(filename).name,
                "original_format": suffix.lstrip(".").upper(),
                "file_size_bytes": len(data),
                "sha256_original": hashlib.sha256(data).hexdigest(),
                "duration_seconds": duration,
                "sample_rate_hz": sample_rate,
                "channel_count": channels,
                "prepared_sample_rate_hz": 16000,
                "prepared_channels": 1,
                "prepared_encoding": "pcm_s16le",
            },
            "provenance": provenance,
            "window_predictions": [
                {
                    "window_index": index,
                    "logits": item["logits"],
                    "bona_fide_score": item["bona_fide_score"],
                    "spoof_score": item["spoof_score"],
                    "predicted_class": (
                        "BONA_FIDE"
                        if item["logits"][0] > item["logits"][1]
                        else "SPOOF"
                        if item["logits"][1] > item["logits"][0]
                        else "UNKNOWN"
                    ),
                }
                for index, item in enumerate(predictions)
            ],
            "detection": {
                "status": "AVAILABLE",
                "authenticity": classification,
                "confidence": max(bona_fide, spoof),
                "bona_fide_score": bona_fide,
                "spoof_score": spoof,
                "provenance": provenance,
                "explanation": (
                    "Experimental model estimate only; "
                    "not verified identity or proof of spoofing."
                ),
            },
        }


# ---------------- ANALYZE API ----------------

@app.post("/api/analyze")
def analyze(
    file: UploadFile = File(...)
) -> dict[str, Any]:

    if app.state.predictor is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Inference model is unavailable. "
                "Check /api/health for model status."
            ),
        )

    chunks: list[bytes] = []
    total = 0

    while chunk := file.file.read(1024 * 1024):
        total += len(chunk)

        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Audio exceeds the 50 MB upload limit.",
            )

        chunks.append(chunk)

    data = b"".join(chunks)
    start = time.perf_counter()

    try:
        with app.state.predictor_lock:
            result = _analyze_bytes(
                data,
                file.filename or "audio",
                file.content_type or "",
            )

        result["processing_time_ms"] = max(
            result["processing_time_ms"],
            (time.perf_counter() - start) * 1000,
        )

        save_analysis(result)

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except (
        AudioProcessingError,
        sf.SoundFileRuntimeError
    ) as exc:
        raise HTTPException(
            status_code=422,
            detail=(
                "Audio preprocessing failed. Verify the file "
                "is a supported, valid recording."
            ),
        ) from exc

    except Exception as exc:
        print("AUDIO INFERENCE ERROR:", repr(exc))

        raise HTTPException(
            status_code=500,
            detail=f"Inference failed ({type(exc).__name__}).",
        ) from exc
