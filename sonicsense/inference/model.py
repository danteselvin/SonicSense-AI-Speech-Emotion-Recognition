"""Load a trusted Phase 2 bundle and classify real audio in memory."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import BinaryIO

import joblib
import sklearn

from sonicsense.audio.features import AudioConfig, FEATURE_SIZES, extract_profiles, read_clip


class SpeechModel:
    def __init__(self, bundle: dict):
        self.estimator = bundle["estimator"]
        self.classes = tuple(bundle["classes"])
        self.profile = bundle["profile"]
        self.version = bundle["model_version"]
        self.architecture = bundle["architecture"]
        self.config = AudioConfig(**bundle["audio_config"])
        if tuple(self.estimator.classes_) != self.classes:
            raise ValueError("The saved class order does not match the estimator.")
        if self.estimator.n_features_in_ != FEATURE_SIZES[self.profile]:
            raise ValueError("The saved feature profile does not match the estimator.")

    @classmethod
    def load(cls, run_directory: Path):
        """Open only artifacts from a trusted local run directory."""
        manifest = json.loads((run_directory / "model_manifest.json").read_text(encoding="utf-8"))
        if manifest["scikit_learn"] != sklearn.__version__:
            raise RuntimeError(f"This bundle requires scikit-learn {manifest['scikit_learn']}.")
        filename = f"{manifest['selected']}.joblib"
        if manifest["file"] != filename or Path(filename).name != filename:
            raise ValueError("Invalid model filename in the run manifest.")
        with (run_directory / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"]:
                raise ValueError("Model checksum does not match the trusted run manifest.")
            stream.seek(0)
            model = cls(joblib.load(stream))
        if (model.architecture, model.profile, model.version) != (
            manifest["selected"], manifest["profile"], manifest["model_version"]
        ):
            raise ValueError("Bundle metadata does not match the trusted run manifest.")
        return model

    def predict_file(self, source: Path | BinaryIO) -> dict:
        started = perf_counter()
        samples, quality = read_clip(source, self.config)
        vector = extract_profiles(samples, self.config)[self.profile]
        probabilities = self.estimator.predict_proba(vector.reshape(1, -1))[0]
        ranked = sorted(zip(self.classes, probabilities), key=lambda pair: pair[1], reverse=True)
        return {
            "label": str(ranked[0][0]),
            "model_scores": [{"label": str(label), "score": float(score)} for label, score in ranked],
            "model_version": self.version,
            "audio": quality,
            "processing_ms": (perf_counter() - started) * 1000,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--run", type=Path, default=Path("artifacts/phase2"))
    args = parser.parse_args()
    print(json.dumps(SpeechModel.load(args.run).predict_file(args.recording), indent=2))


if __name__ == "__main__":
    main()
