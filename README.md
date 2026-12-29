# SonicSense AI

SonicSense is a speech-expression studio built with React, TypeScript, Web Audio, FastAPI, Librosa, and scikit-learn. It records or loads a short speech clip, renders its waveform and spectrogram in the browser, and can request eight ranked acoustic expression scores from a model service. The service validates and processes audio in memory.

This source release omits the training recordings and fitted model. **The prediction and evaluation endpoints require a compatible, separately authorized model bundle and evaluation files.** Without those files the app reports that inference is unavailable. Browser recording, upload preview, playback, and visualization can still run locally. The Sample Library awaits recordings cleared for public redistribution.

## Architecture

```mermaid
flowchart LR
    A["Microphone or file"] --> B["React and Web Audio"]
    B --> C["FastAPI audio validation"]
    C --> D["16 kHz mono and 260 acoustic features"]
    D --> E["StandardScaler and logistic regression"]
    E --> F["Ranked, uncalibrated model scores"]
```

## Local setup

With Python 3.11, create a virtual environment and install `requirements/api-test.txt`. Then start the backend with:

```sh
python -m uvicorn sonicsense.api.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

In a separate terminal, use Node.js 24:

```sh
cd frontend
npm ci
npm run dev
```

Open [Audio Studio](http://127.0.0.1:5173/) and [API docs](http://127.0.0.1:8000/docs). Set `SONICSENSE_RUN_DIR` to a trusted, compatible local run directory for live inference. The browser requires permission and a secure context such as localhost or HTTPS for microphone capture. See the [API, configuration, and privacy notes](docs/local-application.md).

## Evaluation

The locally evaluated model was balanced logistic regression with 260 acoustic features. On 240 acted clips from four held-out RAVDESS speakers it achieved **54.17% accuracy**, **48.78% macro F1**, and **52.03% weighted F1**. The speaker-independent Random Forest reference reached **45.83% accuracy**. Neutral recall was **0 of 16**. These measurements describe the local frozen experiment. Scores are uncalibrated, and the model cannot determine a person’s actual emotions, intentions, honesty, or mental state.

See the [model card](docs/model-card.md), [speaker-independent methodology](docs/speaker-independent-evaluation.md), [historical baseline](docs/historical-baseline.md), and [dataset attribution and release terms](docs/publication.md). To reproduce the RAVDESS run, first obtain the dataset through the authors and follow its terms. With the permitted local speech subset under `data/Audio_Speech_Actors_01-24/` and `requirements/training.txt` installed, run `python -m sonicsense.training.run`.

## Checks

Run `python -m unittest discover -s tests -v` from the repository root and `npm run build` from `frontend/`. Tests requiring the original recordings or model bundles skip on a clean checkout. Browser inference tests require an authorized local corpus fixture and the matching model, plus both local services.

The repository does not include an outbound deployment configuration or grant a separate redistribution license for the project code.
