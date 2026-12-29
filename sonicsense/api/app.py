"""Private-by-default analysis service for the frozen Phase 2 model."""

import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
import json
import logging
import os
from pathlib import Path

import anyio
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import soundfile as sf
from starlette.requests import ClientDisconnect
from threadpoolctl import threadpool_limits

from sonicsense.api.schemas import Prediction
from sonicsense.inference.model import SpeechModel


ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 4 * 1024 * 1024
BODY_TIMEOUT = 10
CONCURRENT_REQUESTS = 2
MEDIA_TYPES = {
    "audio/wav": {"WAV", "WAVEX"},
    "audio/x-wav": {"WAV", "WAVEX"},
    "audio/flac": {"FLAC"},
    "audio/ogg": {"OGG"},
}
logger = logging.getLogger(__name__)


class AudioError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        self.message = message


def evaluation_data(directory: Path) -> dict:
    files = {
        "evaluation": "evaluation.json", "partitions": "partitions.json",
        "benchmark": "benchmark.json", "model": "model_manifest.json",
        "preprocessing": "preprocessing.json", "validation": "validation.json",
    }
    return {
        key: json.loads((directory / filename).read_text(encoding="utf-8"))
        for key, filename in files.items()
    }


def warm_model(model: SpeechModel) -> None:
    sample_rate = model.config.sample_rate
    clock = np.arange(sample_rate) / sample_rate
    signal = 0.15 * np.sin(2 * np.pi * 187 * clock)
    with BytesIO() as stream:
        sf.write(stream, signal, sample_rate, format="WAV", subtype="PCM_16")
        stream.seek(0)
        model.predict_file(stream)


async def read_audio(request: Request) -> bytearray:
    claimed = request.headers.get("content-length")
    if claimed is not None:
        if not claimed.isascii() or not claimed.isdecimal() or len(claimed) > 12:
            raise AudioError(400, "invalid_length", "Invalid request body length.")
        if int(claimed) > MAX_BYTES:
            raise AudioError(413, "audio_too_large", "Audio must be at most 4 MiB.")
    content = bytearray()
    try:
        async with asyncio.timeout(BODY_TIMEOUT):
            async for chunk in request.stream():
                if len(content) + len(chunk) > MAX_BYTES:
                    raise AudioError(413, "audio_too_large", "Audio must be at most 4 MiB.")
                content.extend(chunk)
    except TimeoutError as exc:
        raise AudioError(408, "upload_timeout", "Audio upload timed out.") from exc
    except ClientDisconnect as exc:
        raise AudioError(400, "upload_interrupted", "Audio upload was interrupted.") from exc
    if not content:
        raise AudioError(400, "empty_audio", "Choose a recording before analyzing.")
    return content


def analyze_audio(model: SpeechModel, content: bytearray, media_type: str) -> dict:
    if content[:4] == b"RIFF" and int.from_bytes(content[4:8], "little") + 8 > len(content):
        raise AudioError(422, "invalid_audio", "This WAV recording is truncated.")
    with BytesIO(content) as audio:
        try:
            info = sf.info(audio)
        except sf.LibsndfileError as exc:
            raise AudioError(422, "invalid_audio", "This audio could not be decoded.") from exc
        if info.format not in MEDIA_TYPES[media_type] or (info.format == "OGG" and info.subtype != "VORBIS"):
            raise AudioError(415, "unsupported_format", "Send WAV, FLAC, or Ogg Vorbis audio matching the Content-Type.")
        if not 0 < info.samplerate <= model.config.max_source_rate or info.channels not in (1, 2):
            raise AudioError(422, "unsupported_audio_properties", "Use mono or stereo audio at up to 96 kHz.")
        duration = info.frames / info.samplerate
        if not model.config.minimum_seconds <= duration <= model.config.maximum_seconds:
            raise AudioError(422, "unsupported_duration", "Use a recording between 0.75 and 8 seconds.")
        audio.seek(0)
        try:
            result = model.predict_file(audio)
        except sf.LibsndfileError as exc:
            raise AudioError(422, "invalid_audio", "This audio could not be decoded.") from exc
        except ValueError as exc:
            if str(exc) == "Audio is silent or too quiet.":
                raise AudioError(422, "silent_audio", "The recording is silent or too quiet. Try speaking closer to the microphone.") from exc
            if str(exc) == "Audio is incomplete or contains invalid samples.":
                raise AudioError(422, "invalid_audio", "This audio is incomplete or invalid.") from exc
            raise
    result["audio"]["channels"] = info.channels
    result["audio"]["warnings"] = ["Stereo channels were mixed to mono."] if info.channels == 2 else []
    return result


def create_app(run_directory: Path | None = None) -> FastAPI:
    directory = run_directory or Path(os.environ.get("SONICSENSE_RUN_DIR", ROOT / "artifacts" / "phase2"))

    @asynccontextmanager
    async def lifespan(service: FastAPI):
        service.state.model = None
        service.state.evaluation = None
        service.state.inference_slots = anyio.CapacityLimiter(CONCURRENT_REQUESTS)
        with threadpool_limits(limits=1):
            try:
                service.state.evaluation = evaluation_data(directory)
                model = await anyio.to_thread.run_sync(SpeechModel.load, directory)
                await anyio.to_thread.run_sync(warm_model, model)
                service.state.model = model
            except Exception:
                logger.exception("SonicSense startup did not load and warm the frozen run.")
            yield
        service.state.model = None

    service = FastAPI(title="SonicSense AI", version="1.0.0", lifespan=lifespan)
    origins = [item.strip() for item in os.getenv("SONICSENSE_ALLOWED_ORIGINS", "").split(",") if item.strip()]
    if any(not origin.startswith(("https://", "http://")) or "*" in origin for origin in origins):
        raise ValueError("Set explicit HTTP or HTTPS origins for SONICSENSE_ALLOWED_ORIGINS.")
    if origins:
        service.add_middleware(
            CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"], allow_credentials=False,
        )

    @service.middleware("http")
    async def no_cache(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @service.exception_handler(AudioError)
    async def audio_error(_request: Request, exc: AudioError):
        headers = {"Retry-After": "1"} if exc.status == 429 else None
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, exc.status, headers)

    @service.get("/api/health")
    async def health():
        return {"status": "ok"}

    @service.get("/api/ready")
    async def readiness():
        model = service.state.model
        if model is None:
            raise AudioError(503, "model_unavailable", "The model is unavailable. Try again shortly.")
        return {"status": "ready", "model_version": model.version}

    @service.get("/api/v1/evaluation")
    async def evaluation():
        if service.state.evaluation is None:
            raise AudioError(503, "evaluation_unavailable", "Saved evaluation data is unavailable.")
        return service.state.evaluation

    @service.post(
        "/api/v1/predict",
        response_model=Prediction,
        openapi_extra={"requestBody": {"required": True, "content": {
            mime: {"schema": {"type": "string", "format": "binary"}} for mime in MEDIA_TYPES
        }}},
    )
    async def predict(request: Request):
        model = service.state.model
        if model is None:
            raise AudioError(503, "model_unavailable", "The model is unavailable. Try again shortly.")
        media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
        if media_type not in MEDIA_TYPES:
            raise AudioError(415, "unsupported_format", "Send WAV, FLAC, or Ogg Vorbis audio.")
        limiter = service.state.inference_slots
        try:
            limiter.acquire_nowait()
        except anyio.WouldBlock as exc:
            raise AudioError(429, "server_busy", "Both analysis slots are busy. Please retry.") from exc
        try:
            content = await read_audio(request)
            return await anyio.to_thread.run_sync(analyze_audio, model, content, media_type)
        except AudioError:
            raise
        except Exception:
            logger.exception("Audio analysis failed.")
            raise AudioError(500, "analysis_failed", "Audio analysis failed. Please retry.")
        finally:
            limiter.release()

    return service


app = create_app()
