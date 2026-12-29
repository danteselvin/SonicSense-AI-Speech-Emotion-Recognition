# SonicSense acoustic expression model

The frozen local model `123b2efe280e` is a scikit-learn StandardScaler and class-weighted logistic regression pipeline using 260 acoustic features. It scores angry, calm, disgust, fearful, happy, neutral, sad, and surprised expressions on short speech recordings. Its compressed artifact is 23,566 bytes. This source snapshot omits the fitted artifact and all recordings.

The training corpus was the audio-only speech subset of RAVDESS (Livingstone and Russo, 2018). The frozen split kept actor IDs and exact PCM groups separate across 959 training clips, 240 validation clips, and 240 final test clips. One exact duplicate was excluded. The test comprised four actors. The selected model reached 54.17% accuracy, 48.78% macro F1, and 52.03% weighted F1. It correctly labeled none of the 16 neutral test clips. The original 57.29% historical score came from a clip-level split that allowed speaker overlap.

The intended use is exploration of acoustic expression in short recordings. Generalization to spontaneous speech, new languages, everyday noise and microphones is unverified. Scores are uncalibrated and cannot establish internal feelings or mental health. This model is unsuitable for recruitment decisions, surveillance, or clinical assessment.

See the [evaluation protocol](speaker-independent-evaluation.md) and [publication restrictions](publication.md). Dataset attribution is to Steven R. Livingstone and Frank A. Russo. [RAVDESS dataset](https://doi.org/10.5281/zenodo.1188976)
