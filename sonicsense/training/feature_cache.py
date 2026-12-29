"""Local feature cache keyed by the decoded recording and extractor contract."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from sonicsense.audio import features
from sonicsense.training.dataset import Recording


class FeatureCache:
    def __init__(self, root: Path):
        inputs = {
            "preprocessing": features.config_metadata(),
            "extractor_sha256": hashlib.sha256(Path(features.__file__).read_bytes()).hexdigest(),
            "dependencies": {
                name: version(name)
                for name in ("librosa", "numpy", "scipy", "soundfile", "soxr", "numba")
            },
        }
        fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        self.root = root / fingerprint
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def get(self, dataset: Path, recording: Recording) -> dict[str, np.ndarray]:
        path = self.root / f"{recording.pcm_group}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                profiles = {name: archive[name] for name in features.FEATURE_SIZES}
            self.hits += 1
        else:
            samples, _ = features.read_clip(dataset / recording.path)
            profiles = features.extract_profiles(samples)
            self._validate(profiles)
            with NamedTemporaryFile(dir=self.root, suffix=".npz", delete=False) as output:
                temporary = Path(output.name)
                try:
                    np.savez(output, **profiles)
                    output.close()
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
            self.misses += 1
        self._validate(profiles)
        return profiles

    @staticmethod
    def _validate(profiles: dict[str, np.ndarray]) -> None:
        for name, size in features.FEATURE_SIZES.items():
            vector = profiles[name]
            if vector.shape != (size,) or vector.dtype != np.float32 or not np.isfinite(vector).all():
                raise ValueError(f"Invalid cached or computed {name} feature vector.")
