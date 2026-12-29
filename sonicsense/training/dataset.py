"""Build a deterministic RAVDESS manifest and freeze speaker partitions."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import wave

import numpy as np


LABEL_MAP = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}
CLASSES = tuple(sorted(LABEL_MAP.values()))
SPLIT_SEED = 42
PARTITIONS = ("train", "validation", "test")
WAV_NAME = re.compile(r"03-01-(0[1-8])-(0[12])-(0[12])-(0[12])-(\d{2})\.wav")


@dataclass(frozen=True)
class Recording:
    path: str
    actor: int
    emotion_code: str
    emotion: str
    intensity: int
    statement: int
    repetition: int
    sample_rate: int
    channels: int
    sample_width_bytes: int
    frames: int
    duration_seconds: float
    pcm_group: str
    duplicate_of: str | None
    partition: str | None


def speaker_partitions() -> dict[int, str]:
    """Allocate 16/4/4 speakers, balancing the two RAVDESS actor ID strata."""
    rng = np.random.default_rng(SPLIT_SEED)
    assignments = {}
    for first in (1, 2):
        actors = rng.permutation(list(range(first, 25, 2))).tolist()
        for name, group in zip(PARTITIONS, (actors[:8], actors[8:10], actors[10:])):
            assignments.update(dict.fromkeys(group, name))
    return assignments


def build_manifest(root: Path) -> list[Recording]:
    assignments = speaker_partitions()
    first_of_group = {}
    recordings = []
    for path in sorted(root.glob("*/*.wav")):
        match = WAV_NAME.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected RAVDESS WAV filename: {path.name}")
        code, intensity, statement, repetition, actor_code = match.groups()
        actor = int(actor_code)
        if actor not in assignments or path.parent.name != f"Actor_{actor_code}":
            raise ValueError(f"Unexpected actor directory for {path.name}")
        relative = path.relative_to(root).as_posix()
        with wave.open(str(path), "rb") as wav:
            rate, channels, width, frames = (
                wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()
            )
            pcm = wav.readframes(frames)
        if len(pcm) != frames * width * channels:
            raise ValueError(f"Truncated PCM: {relative}")
        key = hashlib.sha256(f"{rate}/{channels}/{width}/".encode() + pcm).hexdigest()
        representative = first_of_group.setdefault(key, relative)
        duplicate_of = representative if representative != relative else None
        recordings.append(Recording(
            relative, actor, code, LABEL_MAP[code], int(intensity), int(statement), int(repetition),
            rate, channels, width, frames, frames / rate, key, duplicate_of,
            None if duplicate_of else assignments[actor],
        ))
    if Counter(record.actor for record in recordings) != dict.fromkeys(assignments, 60):
        raise ValueError("Expected exactly 60 RAVDESS speech recordings from each of 24 actors.")
    verify_partitions(recordings)
    return recordings


def verify_partitions(recordings: list[Recording]) -> dict:
    actors = defaultdict(set)
    groups = defaultdict(set)
    counts = {name: Counter() for name in PARTITIONS}
    representatives = {record.path: record for record in recordings if record.partition is not None}
    for record in recordings:
        if record.duplicate_of is not None:
            representative = representatives.get(record.duplicate_of)
            if record.partition is not None or representative is None or representative.pcm_group != record.pcm_group:
                raise ValueError("Duplicate is included or its representative is invalid.")
            continue
        if record.partition not in counts:
            raise ValueError("Included recording has no valid partition.")
        actors[record.actor].add(record.partition)
        groups[record.pcm_group].add(record.partition)
        counts[record.partition][record.emotion] += 1

    if any(len(parts) != 1 for parts in actors.values()):
        raise ValueError("Speaker leakage between partitions.")
    if any(len(parts) != 1 for parts in groups.values()):
        raise ValueError("Duplicate audio leakage between partitions.")
    if len(groups) != len(representatives):
        raise ValueError("Expected one included recording per exact PCM group.")
    if any(set(counts[name]) != set(CLASSES) for name in PARTITIONS):
        raise ValueError("Every partition must contain all emotion classes.")
    return {
        name: {
            "actors": sorted(actor for actor, parts in actors.items() if name in parts),
            "clip_count": sum(counts[name].values()),
            "class_counts": dict(sorted(counts[name].items())),
        }
        for name in PARTITIONS
    }


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def freeze_manifest(root: Path, output: Path) -> list[Recording]:
    recordings = build_manifest(root)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "dataset_manifest.json", [asdict(record) for record in recordings])
    write_json(output / "partitions.json", {
        "seed": SPLIT_SEED,
        "strategy": "fixed speaker holdout, balanced by RAVDESS actor ID parity",
        "duplicate_strategy": "retain lexicographically first filename per exact PCM and format hash",
        "exact_duplicate_exclusions": sum(record.duplicate_of is not None for record in recordings),
        "partitions": verify_partitions(recordings),
    })
    return recordings
