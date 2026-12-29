"""Integration tests against the frozen model and actual local audio."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

from sonicsense.api import app as module


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts" / "phase2"
RECORDING = ROOT / "data/Audio_Speech_Actors_01-24/Actor_02/03-01-05-01-01-01-02.wav"
ROUTE = "/api/v1/predict"
WAV = {"Content-Type": "audio/wav"}


def encode(samples, rate=16000, format_name="WAV", subtype=None):
    with BytesIO() as audio:
        sf.write(audio, samples, rate, format=format_name, subtype=subtype)
        return audio.getvalue()


@unittest.skipUnless((RUN / "model_manifest.json").is_file() and RECORDING.is_file(),
                     "Requires the frozen Phase 2 artifacts and local RAVDESS speech")
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = cls.enterClassContext(TestClient(module.create_app(RUN)))
        cls.recording = RECORDING.read_bytes()

    def test_readiness_and_evaluation_match_frozen_artifacts(self):
        self.assertEqual(self.client.get("/api/health").json(), {"status": "ok"})
        ready = self.client.get("/api/ready")
        self.assertEqual(ready.status_code, 200)
        response = self.client.get("/api/v1/evaluation")
        saved = json.loads((RUN / "evaluation.json").read_text())
        self.assertEqual(response.json()["evaluation"], saved)
        self.assertEqual(ready.json()["model_version"], response.json()["model"]["model_version"])
        self.assertNotIn("dataset_manifest", response.json())
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_real_audio_ranked_scores_and_no_audio_files(self):
        before = set(RUN.iterdir())
        response = self.client.post(ROUTE, headers=WAV, content=self.recording)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["label"], "angry")
        self.assertEqual(len(result["model_scores"]), 8)
        values = [entry["score"] for entry in result["model_scores"]]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertAlmostEqual(sum(values), 1.0)
        self.assertFalse(result["scores_calibrated"])
        self.assertGreater(result["processing_ms"], 0)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(set(RUN.iterdir()), before)
        self.assertFalse((ROOT / "temp.wav").exists())

    def test_flac_and_vorbis_decode(self):
        audio, rate = sf.read(RECORDING)
        for kind, mime, subtype in (("FLAC", "audio/flac", "PCM_16"), ("OGG", "audio/ogg", "VORBIS")):
            with self.subTest(kind=kind):
                response = self.client.post(ROUTE, headers={"Content-Type": mime},
                                            content=encode(audio, rate, kind, subtype))
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(len(response.json()["model_scores"]), 8)

    def test_audio_rejection_cases(self):
        cases = (
            (b"", WAV, 400, "empty_audio"),
            (b"broken WAV", WAV, 422, "invalid_audio"),
            (self.recording[:len(self.recording) // 2], WAV, 422, "invalid_audio"),
            (self.recording, {"Content-Type": "audio/mpeg"}, 415, "unsupported_format"),
            (self.recording, {"Content-Type": "audio/flac"}, 415, "unsupported_format"),
            (encode(np.zeros(16000)), WAV, 422, "silent_audio"),
            (encode(np.zeros(16000 * 9)), WAV, 422, "unsupported_duration"),
            (encode(np.zeros(16000 // 2)), WAV, 422, "unsupported_duration"),
            (b"x" * (module.MAX_BYTES + 1), WAV, 413, "audio_too_large"),
        )
        for body, headers, status, code in cases:
            with self.subTest(code=code):
                response = self.client.post(ROUTE, headers=headers, content=body)
                self.assertEqual(response.status_code, status, response.text)
                self.assertEqual(response.json()["error"]["code"], code)

    def test_streamed_limit_without_content_length(self):
        def oversized():
            for _ in range(5):
                yield b"x" * 1024 * 1024

        response = self.client.post(ROUTE, headers=WAV, content=oversized())
        self.assertEqual(response.status_code, 413, response.text)

    def test_parallel_requests_use_isolated_buffers(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            requests = [pool.submit(self.client.post, ROUTE, headers=WAV, content=self.recording) for _ in range(2)]
        results = [request.result() for request in requests]
        self.assertEqual([result.status_code for result in results], [200, 200])
        self.assertEqual(results[0].json()["model_scores"], results[1].json()["model_scores"])

    def test_capacity_limit_releases_slots(self):
        started = Barrier(3)
        release = Event()
        analyze_audio = module.analyze_audio

        def gated(*args):
            started.wait(timeout=4)
            release.wait(timeout=4)
            return analyze_audio(*args)

        with patch.object(module, "analyze_audio", gated), ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(self.client.post, ROUTE, headers=WAV, content=self.recording) for _ in range(2)]
            try:
                started.wait(timeout=4)
                rejected = self.client.post(ROUTE, headers=WAV, content=self.recording)
                self.assertEqual(rejected.status_code, 429)
                self.assertEqual(rejected.json()["error"]["code"], "server_busy")
            finally:
                release.set()
            self.assertEqual(Counter(task.result().status_code for task in tasks), {200: 2})
        self.assertEqual(self.client.post(ROUTE, headers=WAV, content=self.recording).status_code, 200)


class MissingModelTests(unittest.TestCase):
    def test_missing_bundle_has_clear_readiness_and_error_response(self):
        with TemporaryDirectory() as directory:
            with self.assertLogs("sonicsense.api.app", level="ERROR"):
                with TestClient(module.create_app(Path(directory))) as client:
                    self.assertEqual(client.get("/api/health").status_code, 200)
                    self.assertEqual(client.get("/api/ready").status_code, 503)
                    response = client.post(ROUTE, headers=WAV, content=b"recording")
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.json()["error"]["code"], "model_unavailable")
