# Speaker-independent evaluation

## Protocol

The manifest records every local RAVDESS speech WAV with its actor, statement, intensity, repetition, expression label, PCM format, duration, exact audio hash, and partition. A seed of 42 fixes a speaker split with equal odd and even RAVDESS actor IDs within each group. One duplicate of a happy clip from Actor 07 was excluded before feature extraction. The two files remain in the original dataset. The exact-PCM check includes sample rate, channel count, and sample width. Near-duplicate and transformed recordings were not evaluated.

| Partition | Clips | Actors |
|---|---:|---|
| Training | 959 | 16 |
| Validation | 240 | 4 (09, 14, 21, 22) |
| Final test | 240 | 4 (02, 03, 08, 17) |

The experiment checks that neither actor IDs nor exact PCM groups overlap. Candidates train on the 16 training actors and are compared on the fixed four validation actors. The selection rule is highest validation macro F1, then weighted F1, then declared candidate order. The selected model and the prespecified Random Forest reference are refitted on the 20 development actors. Their artifacts are saved before feature extraction or scoring on the final actors. The experiment uses one fixed split per role, so results can vary with the choice of held-out actors.

## Features and candidates

SoundFile decodes bounded mono or stereo clips. Preprocessing downmixes to mono, resamples to 16 kHz with soxr HQ, removes DC, preserves relative amplitude, and rejects recordings shorter than 0.75 s, longer than 8 s, or below the RMS floor. Clip duration is otherwise preserved. The feature extractor uses a 25 ms Hann window, 10 ms hop, and a 512-point FFT.

The reference profile mirrors the legacy feature categories with 40 mean MFCCs, 12 mean chroma bins, and 128 mean Mel powers under the shared audio policy. The expanded profile uses 260 values from mean and standard deviation of 24 MFCCs, their first deltas, 12 chroma bins, 64 pooled log-Mel bands, spectral centroid, bandwidth, rolloff, flatness, zero-crossing rate, and RMS. Reusable features are cached by PCM hash, feature implementation digest, preprocessing configuration, and dependency versions.

| Candidate | Validation accuracy | Validation macro F1 |
|---|---:|---:|
| Reference 300-tree Random Forest | 30.83% | 25.20% |
| Expanded balanced 300-tree Random Forest | 42.08% | 40.35% |
| Scaled, class-weighted logistic regression | 41.67% | **41.20%** |

The selected pipeline uses a fitted StandardScaler and class-weighted logistic regression with `C=0.5`. Class weights and scaling are determined from each fitting set. The expanded Random Forest was scored on validation only.

## Results and limits

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Historical Random Forest, clip-level split | 57.29% | 56.29% | 56.97% |
| Speaker-independent Random Forest reference | 45.83% | 42.37% | 44.53% |
| Speaker-independent selected logistic regression | **54.17%** | **48.78%** | **52.03%** |

On the 240-clip final test set, the selected model correctly classified 130 clips. Fearful recall was 81.25%. Neutral recall was 0 of 16, and sad recall was 9 of 32. The corpus contains acted expressions in controlled conditions. Performance on spontaneous speech, additional languages, everyday noise, and representative microphones is unknown. The model estimates learned acoustic patterns. It cannot establish a person's actual emotional or mental state.

The classifier returns ranked model scores. They are uncalibrated. The validation coverage table in `validation.json` is exploratory. At a 0.75 top-score threshold, accuracy among covered clips was 46.25% with 160 of 240 clips covered. A threshold alone would not justify a high-confidence claim.

The selected compressed bundle is 23,566 bytes. In a fresh Windows process with the Librosa/Numba disk cache populated, 40 sequential requests measured 16.3 ms median and 21.1 ms p95 end-to-end. First-request processing took 3.31 s after loading the model. Peak process working set was 217.8 MiB, including imports and feature extraction. Eight direct WAV smoke tests across the four held-out actors produced four correct labels. These examples were fixed by actor and path and are separate from the aggregate 240-clip results. All nine Phase 2 automated tests passed.

## Local outputs

- `dataset_manifest.json` and `partitions.json` record the frozen data and duplicate checks.
- `training_config.json`, `preprocessing.json`, `class_mapping.json`, and `model_manifest.json` describe reproduction and loading.
- `validation.json` and `evaluation.json` contain the recorded metrics, including per-class precision, recall, F1, support, and raw confusion counts.
- Model bundles, classification reports, and confusion PNGs are saved in `artifacts/phase2/`. Those weights stay local pending release review.
- `inference_examples.json` records one genuine held-out example per class across all four test actors. `benchmark.json` records end-to-end latency and resident memory from a fresh local process.

For the next phase, use one CPU FastAPI worker, load the trusted bundle at startup, and limit concurrent audio preprocessing. Linux cold-start, deployment bundle size, and peak memory under concurrent requests still need measurement. The project remains a portfolio demonstration given the measurement limits and weak neutral-class performance.
