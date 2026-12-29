"""Split, feature parity, reproducibility, and real-audio inference checks."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from sonicsense.audio.features import CONFIG, FEATURE_SIZES, extract_profiles, read_clip
from sonicsense.evaluation.metrics import collect_metrics
from sonicsense.inference.model import SpeechModel
from sonicsense.training.dataset import CLASSES, Recording, build_manifest, speaker_partitions, verify_partitions
from sonicsense.training.feature_cache import FeatureCache
from sonicsense.training.run import CANDIDATES, REFERENCE, candidate, choose_model


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "Audio_Speech_Actors_01-24"
RUN = ROOT / "artifacts" / "phase2"


def sample_manifest() -> list[Recording]:
    return [
        Recording(
            f"{actor}/{label}.wav", actor, "01", label, 1, 1, 1, 48000, 1, 2, 48000, 1.0,
            f"{actor}-{label}", None, partition,
        )
        for actor, partition in enumerate(("train", "validation", "test"), start=1)
        for label in CLASSES
    ]


class SplitTests(unittest.TestCase):
    def test_frozen_partition_assignments(self):
        split = speaker_partitions()
        self.assertEqual({actor for actor, name in split.items() if name == "test"}, {2, 3, 8, 17})
        self.assertEqual({actor for actor, name in split.items() if name == "validation"}, {9, 14, 21, 22})
        self.assertEqual(sum(name == "train" for name in split.values()), 16)
        self.assertEqual(split, speaker_partitions())

    def test_speaker_leakage_is_rejected(self):
        records = sample_manifest()
        records[-1] = replace(records[-1], actor=records[0].actor)
        with self.assertRaisesRegex(ValueError, "Speaker leakage"):
            verify_partitions(records)

    def test_duplicate_audio_leakage_is_rejected(self):
        records = sample_manifest()
        records[-1] = replace(records[-1], pcm_group=records[0].pcm_group)
        with self.assertRaisesRegex(ValueError, "Duplicate audio leakage"):
            verify_partitions(records)

    @unittest.skipUnless(DATASET.is_dir(), "Requires the local RAVDESS corpus")
    def test_real_manifest_matches_frozen_run(self):
        from dataclasses import asdict

        left, right = build_manifest(DATASET), build_manifest(DATASET)
        self.assertEqual(left, right)
        splits = verify_partitions(left)
        self.assertEqual([splits[name]["clip_count"] for name in ("train", "validation", "test")], [959, 240, 240])
        self.assertEqual(sum(record.duplicate_of is not None for record in left), 1)
        if (RUN / "dataset_manifest.json").is_file():
            saved = json.loads((RUN / "dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual([asdict(record) for record in left], saved)


class PreprocessingTests(unittest.TestCase):
    def test_mono_resampling_and_feature_reuse(self):
        with TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            clock = np.arange(48000) / 48000
            samples = (0.2 * np.sin(2 * np.pi * 210 * clock)).astype(np.float32)
            path = root / "example.wav"
            sf.write(path, np.column_stack((samples, samples)), 48000)
            mono, info = read_clip(path)
            self.assertEqual(len(mono), CONFIG.sample_rate)
            self.assertEqual(info["duration_seconds"], 1)
            self.assertAlmostEqual(float(mono.mean()), 0.0, places=6)

            expected = extract_profiles(mono)
            entry = replace(sample_manifest()[0], path=path.name)
            cache = FeatureCache(root / "cache")
            first, second = cache.get(root, entry), cache.get(root, entry)
            self.assertEqual((cache.hits, cache.misses), (1, 1))
            for profile, size in FEATURE_SIZES.items():
                self.assertEqual(first[profile].shape, (size,))
                np.testing.assert_array_equal(first[profile], expected[profile])
                np.testing.assert_array_equal(first[profile], second[profile])

    def test_silence_and_duration_limits(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "silence.wav"
            sf.write(path, np.zeros(16000), 16000)
            with self.assertRaisesRegex(ValueError, "silent"):
                read_clip(path)
            sf.write(path, np.zeros(16000 * 9), 16000)
            with self.assertRaisesRegex(ValueError, "duration"):
                read_clip(path)


class EvaluationTests(unittest.TestCase):
    def test_seeded_reference_metrics_and_candidate_selection_are_reproducible(self):
        rng = np.random.default_rng(7)
        labels = np.repeat(CLASSES, 8)
        vectors = rng.normal(size=(len(labels), 16))
        development = np.tile(np.arange(8) < 6, len(CLASSES))
        scores = []
        with threadpool_limits(limits=1):
            for jobs in (1, 2):
                model = candidate(REFERENCE, jobs).fit(vectors[development], labels[development])
                predictions = model.predict(vectors[~development])
                scores.append(collect_metrics(labels[~development], predictions, CLASSES))
        self.assertEqual(scores[0], scores[1])
        self.assertEqual(np.asarray(scores[0]["confusion_matrix"]).sum(), 16)
        same_scores = dict.fromkeys(reversed(CANDIDATES), scores[0])
        self.assertEqual(choose_model(same_scores), REFERENCE)

    @unittest.skipUnless((RUN / "evaluation.json").is_file(), "Requires a completed Phase 2 run")
    def test_saved_evaluation_uses_validation_winner_and_a_frozen_test_set(self):
        validation = json.loads((RUN / "validation.json").read_text(encoding="utf-8"))
        evaluation = json.loads((RUN / "evaluation.json").read_text(encoding="utf-8"))
        winner = choose_model(validation["candidates"])
        self.assertEqual(winner, evaluation["selected"])
        self.assertEqual(set(evaluation["test"]), {REFERENCE, winner})
        for score in evaluation["test"].values():
            matrix = np.asarray(score["confusion_matrix"])
            self.assertEqual(matrix.sum(), 240)
            self.assertAlmostEqual(float(matrix.trace() / matrix.sum()), score["accuracy"])

    @unittest.skipUnless(
        DATASET.is_dir() and (RUN / "model_manifest.json").is_file(),
        "Requires trained weights and local corpus audio",
    )
    def test_heldout_audio_inference_matches_shared_feature_pipeline(self):
        row = next(entry for entry in json.loads((RUN / "dataset_manifest.json").read_text(encoding="utf-8"))
                   if entry["partition"] == "test")
        source = DATASET / row["path"]
        with threadpool_limits(limits=1):
            model = SpeechModel.load(RUN)
            result = model.predict_file(source)
            mono, audio = read_clip(source, model.config)
            vector = extract_profiles(mono, model.config)[model.profile]
            scores = model.estimator.predict_proba(vector.reshape(1, -1))[0]
        self.assertEqual(result["audio"], audio)
        self.assertEqual(result["label"], model.classes[int(scores.argmax())])
        self.assertAlmostEqual(sum(item["score"] for item in result["model_scores"]), 1.0)
        actual = {item["label"]: item["score"] for item in result["model_scores"]}
        self.assertEqual(actual, dict(zip(model.classes, scores, strict=True)))
