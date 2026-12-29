# Local application

## Audio transport and privacy

The React and TypeScript studio uses an AudioWorklet to capture mono PCM from the microphone and produce a standard WAV file. Browser-supported local files are decoded with Web Audio and normalized to the same WAV transport. WAV and MP3 upload paths are covered by browser tests. Support for other compressed uploads depends on the browser decoder. The directly callable API accepts WAV, FLAC, and Ogg Vorbis by content type and verified container. It rejects mismatched types.

The browser needs localhost or HTTPS and explicit microphone permission. Playback, waveform, spectrogram, spectrum, and level are computed from audio in the browser. The service receives the current clip only upon Analyze audio or Analyze sample. The API bounds continuous request streams to 4 MiB and ten seconds of body-read time. Audio must be 0.75–8 seconds, mono or stereo, at most 96 kHz, and pass the saved model's RMS floor. Client-side uploads have an 8 MiB input cap before decoding. Two server slots bound request-body memory and CPU work per process. Audio is decoded from memory, and buffers are released after each request. The API logs no audio bytes or filenames.

The top label is an experimental acoustic expression prediction. Model scores are uncalibrated. Audio validation can detect unsuitable inputs such as silence or a malformed file. The evaluation does not establish a threshold at which an expression can be treated as certain.

## HTTP endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Process liveness |
| GET | `/api/ready` | Model readiness and frozen version after warm-up |
| GET | `/api/v1/evaluation` | Saved metrics, split summaries, model metadata, and Phase 2 benchmark |
| POST | `/api/v1/predict` | Raw audio bytes with an appropriate `Content-Type` |
| GET | `/docs` | OpenAPI interface for local development |

Prediction responses include the top label, eight ranked model scores, an explicit calibration flag, duration, channels, source sample rate, RMS, quality notes, server processing time, and model version. Operational failures have an `error` object containing a stable `code` and a user-safe `message`. A busy service returns 429 with `Retry-After`. The readiness endpoint reports 503 if bundle loading or warm-up fails.

The Vite development server proxies `/api` to the loopback FastAPI service. For a separately hosted frontend, set the build-time `VITE_API_ORIGIN` to the backend origin and `SONICSENSE_ALLOWED_ORIGINS` on the backend to the exact permitted frontend origin. Defaults keep cross-origin requests disabled. Model bundles must be controlled by the operator. Digest matching verifies the bundle against the trusted manifest, and joblib deserialization executes in the service process.

## Sample release gate

The sample manifest at `frontend/src/samples.json` is empty. The library supports playback, selection, and real inference once an owner supplies authorized clips. Each entry requires an ID, title, description, local `/samples/` file path, license or permission record, and attribution. Place approved recordings under `frontend/public/samples/` only after reviewing redistribution rights and the release contents. The local corpus, private files, and smoke-test audio are kept outside frontend assets.

## Verification

- API integration: `python -m unittest discover -s tests -p test_api.py -v`
- Frontend type check and production build: `npm run build` from `frontend/`
- Chrome end to end: run both services, then `npm test` from `frontend/`. Tests require the local RAVDESS fixture and use Chrome’s fake microphone device fed with that existing speech WAV. This checks the real browser capture pipeline without opening a physical microphone. The browser also tests an explicit denied permission via its DevTools permission API.
- If a fresh backend environment is used, set `SONICSENSE_TEST_PYTHON` to its Python executable for the MP3 fixture conversion in browser tests.
- Playwright writes local screenshots to `artifacts/phase4-review/` using a generic file label for the verified corpus clip.

The Windows verification run passed eight API integration tests, six Chrome end-to-end tests, and the TypeScript and Vite production build. The API returned eight scores for a held-out RAVDESS WAV and classified it as `angry`, matching its dataset label. Browser tests also covered MP3 drag-and-drop, playback, signal plots, silent audio, response recovery, and keyboard navigation. Microphone testing used a browser test device. Physical microphones and Linux deployment behavior were not exercised.

## Hosting assessment for the next phase

A static Vercel Hobby frontend with a separate single-worker FastAPI service is the preferred architecture for a free portfolio demo. Render Free is a candidate if a clean Linux build, cold startup, and concurrent requests fit its memory budget. The local Windows benchmark is not a Linux hosting measurement. Expect the service to sleep during inactivity under Render's free plan. Leave production publication and the exact artifact release list for approval. [Vercel Hobby](https://vercel.com/docs/plans/hobby) · [Render free services](https://render.com/docs/free) · [Render instance pricing](https://render.com/pricing)
