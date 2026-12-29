"""Compatibility checks for the preserved local baseline."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import sklearn

from extract_features import extract_features
from sonicsense.inference import legacy


EXAMPLE = (
    legacy.PROJECT_ROOT / "data" / "Audio_Speech_Actors_01-24"
    / "Actor_01" / "03-01-01-01-01-01-01.wav"
)
LABELS = ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]


class LegacyTests(unittest.TestCase):
    def test_incompatible_version_is_rejected_before_unpickling(self):
        with patch.object(sklearn, "__version__", "0.0"), patch.object(legacy.joblib, "load") as load:
            with self.assertRaisesRegex(RuntimeError, "requires scikit-learn 1.6.0"):
                legacy.load_artifacts()
            load.assert_not_called()

    def test_changed_artifact_is_rejected_before_unpickling(self):
        with TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "emotion_model.pkl").write_bytes(b"unexpected artifact bytes")

            with (
                patch.object(sklearn, "__version__", legacy.SKLEARN_VERSION),
                patch.object(legacy, "MODEL_DIR", model_dir),
                patch.object(legacy.joblib, "load") as load,
            ):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    legacy.load_artifacts()
                load.assert_not_called()

    @unittest.skipUnless(sklearn.__version__ == legacy.SKLEARN_VERSION, "Requires the legacy environment")
    def test_original_artifacts_load_and_match_contract(self):
        model, scaler, encoder = legacy.load_artifacts()
        self.assertEqual(model.n_features_in_, 180)
        self.assertEqual(scaler.n_features_in_, 180)
        self.assertEqual(len(model.estimators_), 300)
        self.assertEqual(encoder.classes_.tolist(), LABELS)

    @unittest.skipUnless(EXAMPLE.is_file(), "Requires the local RAVDESS speech subset")
    def test_legacy_feature_shape_and_determinism(self):
        first = extract_features(str(EXAMPLE))
        second = extract_features(str(EXAMPLE))
        self.assertEqual(first.shape, (180,))
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, second)

    @unittest.skipUnless(
        sklearn.__version__ == legacy.SKLEARN_VERSION and EXAMPLE.is_file(),
        "Requires the legacy environment and local example audio",
    )
    def test_predicts_from_corpus_audio(self):
        self.assertIn(legacy.predict_file(EXAMPLE), LABELS)
