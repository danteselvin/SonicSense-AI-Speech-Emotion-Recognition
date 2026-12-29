"""Run a frozen, speaker-independent RAVDESS experiment on CPU."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from sonicsense.audio.features import CONFIG, config_metadata
from sonicsense.evaluation.metrics import collect_metrics, export_report
from sonicsense.training.dataset import CLASSES, LABEL_MAP, freeze_manifest, write_json
from sonicsense.training.feature_cache import FeatureCache


SEED = 42
REFERENCE = "reference_random_forest"
CANDIDATES = {
    REFERENCE: ("reference", {"n_estimators": 300, "random_state": SEED}),
    "balanced_random_forest": (
        "expanded", {"n_estimators": 300, "class_weight": "balanced_subsample",
                     "min_samples_leaf": 2, "random_state": SEED}
    ),
    "balanced_logistic_regression": (
        "expanded", {"C": 0.5, "class_weight": "balanced", "max_iter": 1000, "random_state": SEED}
    ),
}


def candidate(name: str, jobs: int):
    _, params = CANDIDATES[name]
    if name == "balanced_logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(**params))
    return RandomForestClassifier(**params, n_jobs=jobs)


def choose_model(validation: dict[str, dict]) -> str:
    """Select by macro F1, then weighted F1, then stable candidate ordering."""
    return max(validation, key=lambda name: (
        validation[name]["macro_f1"], validation[name]["weighted_f1"], -list(CANDIDATES).index(name)
    ))


def dataset_arrays(partitions, root: Path, cache: FeatureCache, include: set[str]):
    arrays = {}
    for partition in sorted(include):
        rows = [record for record in partitions if record.partition == partition]
        extracted = [cache.get(root, row) for row in rows]
        arrays[partition] = {
            "labels": np.asarray([row.emotion for row in rows]),
            **{profile: np.stack([value[profile] for value in extracted]) for profile in extracted[0]},
        }
    return arrays


def fit_models(development: dict, jobs: int) -> tuple[dict, str]:
    train, validation = development["train"], development["validation"]
    results = {}
    for name, (profile, _) in CANDIDATES.items():
        started = perf_counter()
        model = candidate(name, jobs).fit(train[profile], train["labels"])
        elapsed = perf_counter() - started
        predicted = model.predict(validation[profile])
        scores = model.predict_proba(validation[profile]).max(axis=1)
        correct = predicted == validation["labels"]
        results[name] = {
            **collect_metrics(validation["labels"], predicted, CLASSES),
            "fit_seconds": elapsed,
            "score_coverage": [
                {
                    "minimum_model_score": threshold,
                    "covered": int(np.count_nonzero(scores >= threshold)),
                    "accuracy_when_covered": float(correct[scores >= threshold].mean())
                    if np.any(scores >= threshold) else None,
                }
                for threshold in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
            ],
        }
        print(f"{name}: validation macro F1 {results[name]['macro_f1']:.4f}", flush=True)
    return results, choose_model(results)


def refit(name: str, development: dict, jobs: int):
    profile, _ = CANDIDATES[name]
    train, validation = development["train"], development["validation"]
    model = candidate(name, jobs).fit(
        np.concatenate((train[profile], validation[profile])),
        np.concatenate((train["labels"], validation["labels"])),
    )
    if isinstance(model, RandomForestClassifier):
        model.set_params(n_jobs=1)
    return model


def model_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(dataset: Path, output: Path, cache_dir: Path, jobs: int) -> dict:
    if (output / "evaluation.json").exists():
        raise FileExistsError("This run is complete. Choose a new output directory to reproduce it.")
    started = perf_counter()
    recordings = freeze_manifest(dataset, output)
    cache = FeatureCache(cache_dir)
    development = dataset_arrays(recordings, dataset, cache, {"train", "validation"})
    with threadpool_limits(limits=1):
        validation, selected = fit_models(development, jobs)
        write_json(output / "validation.json", {
            "selection_rule": "Highest macro F1, then weighted F1, then declared candidate order",
            "selected": selected,
            "candidates": validation,
        })
        manifest_digest = model_digest(output / "dataset_manifest.json")
        run_id = hashlib.sha256(json.dumps({
            "manifest": manifest_digest, "preprocessing": config_metadata(), "selected": selected,
            "parameters": CANDIDATES[selected][1],
        }, sort_keys=True).encode()).hexdigest()[:12]
        contenders = dict.fromkeys((REFERENCE, selected))
        contenders = {name: refit(name, development, jobs) for name in contenders}

        # Freeze selection and final fitted weights before opening test audio for feature extraction.
        for name, estimator in contenders.items():
            bundle_path = output / f"{name}.joblib"
            joblib.dump({
                "estimator": estimator, "architecture": name, "model_version": run_id,
                "classes": CLASSES, "profile": CANDIDATES[name][0], "audio_config": asdict(CONFIG),
            }, bundle_path, compress=3)
        selected_path = output / f"{selected}.joblib"
        write_json(output / "model_manifest.json", {
            "selected": selected, "model_version": run_id, "file": selected_path.name,
            "sha256": model_digest(selected_path), "bytes": selected_path.stat().st_size,
            "scikit_learn": version("scikit-learn"), "profile": CANDIDATES[selected][0],
        })
        write_json(output / "preprocessing.json", config_metadata())
        write_json(output / "class_mapping.json", {"model_order": CLASSES, "ravdess_codes": LABEL_MAP})
        write_json(output / "training_config.json", {
            "seed": SEED, "dataset_manifest_sha256": manifest_digest,
            "candidate_order": list(CANDIDATES),
            "candidates": {name: {"profile": profile, "parameters": params}
                           for name, (profile, params) in CANDIDATES.items()},
            "classifier_train_jobs": jobs, "native_threads": 1,
            "python": platform.python_version(),
            "packages": {name: version(name) for name in (
                "scikit-learn", "numpy", "scipy", "joblib", "librosa", "soundfile", "soxr", "numba"
            )},
        })

        print(f"Selected {selected}; opening the held-out test set.", flush=True)
        test = dataset_arrays(recordings, dataset, cache, {"test"})["test"]
        final = {}
        for name, estimator in contenders.items():
            predicted = estimator.predict(test[CANDIDATES[name][0]])
            final[name] = collect_metrics(test["labels"], predicted, CLASSES)
            export_report(output, name, final[name], CLASSES)
    evaluation = {
        "historical_clip_split": {"accuracy": 165 / 288, "samples": 288},
        "reference": REFERENCE, "selected": selected, "classes": CLASSES,
        "test": final, "cache": {"hits": cache.hits, "misses": cache.misses},
        "run_seconds": perf_counter() - started,
    }
    write_json(output / "evaluation.json", evaluation)
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/Audio_Speech_Actors_01-24"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase2"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/phase2-features"))
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    results = run(args.dataset, args.output, args.cache, args.jobs)
    for name, result in results["test"].items():
        print(f"{name}: test accuracy {result['accuracy']:.4f}, macro F1 {result['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
