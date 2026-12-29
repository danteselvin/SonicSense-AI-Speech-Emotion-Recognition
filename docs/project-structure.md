# Project structure

The original experiment remains in place as a record. The new structure gives each layer a separate entry point and keeps future runs from overwriting the historical files.

| Layer | Path | Status |
|---|---|---|
| Historical experiment | Root Python files, notebook, plots, and `models/` | Preserved in place |
| Runtime and training environments | `requirements/` | Legacy loader, current ML runtime, and training dependency sets |
| Historical features | `extract_features.py` | Reused by the historical loader |
| Model inference | `sonicsense/inference/` | Historical loader and local CLI for the selected model |
| Tests | `tests/` | Compatibility, split integrity, preprocess parity, metrics, and real-audio inference |
| Documentation | `docs/` | Baseline provenance, architecture boundaries, and publication rules |
| Dataset and training | `sonicsense/training/` | Deterministic manifest, feature cache, and speaker-based experiment |
| Audio preprocessing | `sonicsense/audio/` | Shared audio policy for training and inference |
| Evaluation | `sonicsense/evaluation/` | Frozen-split reports, confusion matrices, and local resource benchmarks |
| HTTP service | `sonicsense/api/` | FastAPI lifespan, validation, transient inference, and evaluation endpoint |
| Web application | `frontend/` | React and TypeScript audio studio, analytics, and Playwright coverage |

Tracked evaluation summaries can live under `docs/`. Local data, fitted models, caches, and run outputs belong in ignored directories. The root prototype is historical and is not the public service entry point.
