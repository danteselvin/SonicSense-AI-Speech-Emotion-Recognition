# Historical Random Forest baseline

The original source, model bundle, charts, and dataset are preserved in place. The safe local baseline entry point is `python -m sonicsense.inference.legacy <audio-path>` with the dependencies in `requirements/legacy.txt`.

| Property | Verified value |
|---|---|
| Estimator | scikit-learn RandomForestClassifier, 300 trees, seed 42 |
| Fitting samples | 1,152 |
| Input | 180 features, in the order 40 mean MFCCs, 12 mean chroma bins, 128 mean Mel bands |
| Audio policy | Mono decoding, original sample rate, no fixed duration |
| Label order | angry, calm, disgust, fearful, happy, neutral, sad, surprised |
| Model size | 20,921,609 bytes, plus a 4,935-byte scaler and a 615-byte encoder |
| Serialization version | scikit-learn 1.6.0 for all three artifacts |
| Original local runtime | Python 3.11.4, scikit-learn 1.8.0, NumPy 2.3.5, Librosa 0.11.0, SoundFile 0.13.1, joblib 1.5.2, Gradio 6.1.0 |

The archived loader requires scikit-learn 1.6.0 and checks each original artifact against its recorded SHA-256 digest before loading it. The exact historical environment beyond scikit-learn is unknown. The legacy requirements pin a compatible environment without changing the original virtual environment or model files. Joblib artifacts are executable on load, so the loader is limited to the reviewed local files. [scikit-learn persistence guidance](https://scikit-learn.org/stable/model_persistence.html)

Phase 1 verification used a clean Windows Python 3.11.4 environment. Dependency checks and all five compatibility tests passed. The original artifacts loaded together, feature extraction was deterministic for the smoke-test clip, and the CLI predicted `neutral` from the local Actor 01 reference clip. This smoke test verifies the execution path. It does not measure generalization or latency.

## Dataset

The workspace contains the audio-only speech subset of RAVDESS, 1,440 WAVs from 24 actors. Seven classes have 192 clips each and neutral has 96. All files are 48 kHz, 16-bit PCM. Clip lengths range from about 2.94 to 5.27 seconds. RAVDESS contains acted North American English with repeated prompts and controlled recording conditions. The local copy contains one pair of files with identical PCM audio.

Livingstone and Russo, 2018, *The Ryerson Audio-Visual Database of Emotional Speech and Song*. [Dataset record](https://doi.org/10.5281/zenodo.1188976) · [Dataset paper](https://doi.org/10.1371/journal.pone.0196391) · [Lab documentation](https://smartlaboratory.org/resources/speech-song-database-ravdess/)

## Recorded historical results

The original local confusion matrix contains 165 correct predictions among 288 clips. Accuracy is **57.29%**, macro F1 is **56.29%**, and weighted F1 is **56.97%**, calculated from that matrix. The original chart files are retained locally. No saved run manifest links the exact model bundle to the matrix.

The legacy training code stratified the split by clip rather than grouping it by speaker. These scores describe the old clip-level evaluation. Performance on unseen speakers, spontaneous speech, other languages, and everyday recordings remains unmeasured.
