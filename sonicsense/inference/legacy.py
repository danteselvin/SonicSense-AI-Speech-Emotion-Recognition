"""Load and score the preserved Random Forest in its compatible environment."""

import argparse
import hashlib
from pathlib import Path

import joblib
import sklearn

from extract_features import extract_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
SKLEARN_VERSION = "1.6.0"
ARTIFACT_HASHES = {
    "emotion_model.pkl": "4a0e9d89bc95e4080f9d3ab9c98d4cf8eed7279eae43e6204a5ec43cdea859f0",
    "scaler.pkl": "3ce76fdf5d57a75c8c0b559e1bfdd6b7a7bff2bdcc1d9741c9bce868965b9cab",
    "label_encoder.pkl": "0e33613bdc9811125cc7e976f60a6691012f313cc9e92052d111c7dc362e1572",
}


def load_artifacts():
    """Load only the three reviewed baseline files from the project checkout."""
    if sklearn.__version__ != SKLEARN_VERSION:
        raise RuntimeError(
            f"The historical model requires scikit-learn {SKLEARN_VERSION}. "
            f"Found {sklearn.__version__}. Use requirements/legacy.txt."
        )

    artifacts = []
    for filename, expected_hash in ARTIFACT_HASHES.items():
        with (MODEL_DIR / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"Historical artifact checksum mismatch for {filename}.")
            stream.seek(0)
            artifacts.append(joblib.load(stream))
    model, scaler, encoder = artifacts
    return model, scaler, encoder


def predict_file(audio_path: Path) -> str:
    """Run real audio inference using the preserved extractor and artifact bundle."""
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    model, scaler, encoder = load_artifacts()
    features = extract_features(str(audio_path)).reshape(1, -1)
    prediction = model.predict(scaler.transform(features))
    return str(encoder.inverse_transform(prediction)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_path", type=Path)
    args = parser.parse_args()
    print(predict_file(args.audio_path))


if __name__ == "__main__":
    main()
