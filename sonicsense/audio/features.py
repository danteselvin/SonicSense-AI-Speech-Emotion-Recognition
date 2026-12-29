"""Versioned audio-to-feature contract for training and inference."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import soxr


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    minimum_seconds: float = 0.75
    maximum_seconds: float = 8.0
    minimum_rms: float = 0.0005
    max_source_rate: int = 96000
    n_fft: int = 512
    window_length: int = 400
    hop_length: int = 160
    mel_bands: int = 128
    feature_version: str = "acoustic-v1"


CONFIG = AudioConfig()
FEATURE_SIZES = {"reference": 180, "expanded": 260}


def read_clip(source: Path, config: AudioConfig = CONFIG) -> tuple[np.ndarray, dict]:
    """Decode a bounded recording into the canonical mono representation."""
    with sf.SoundFile(source) as audio:
        if audio.samplerate > config.max_source_rate or audio.channels not in (1, 2):
            raise ValueError("Unsupported sample rate or channel count.")
        duration = audio.frames / audio.samplerate
        if not config.minimum_seconds <= duration <= config.maximum_seconds:
            raise ValueError("Audio duration is outside the supported range.")
        samples = audio.read(dtype="float32", always_2d=True)
        if len(samples) != audio.frames or not np.isfinite(samples).all():
            raise ValueError("Audio is incomplete or contains invalid samples.")
        mono = samples.mean(axis=1)
        source_rate = audio.samplerate

    if source_rate != config.sample_rate:
        mono = soxr.resample(mono, source_rate, config.sample_rate, quality="HQ")
    mono -= mono.mean()
    rms = float(np.sqrt(np.mean(mono ** 2)))
    if rms < config.minimum_rms:
        raise ValueError("Audio is silent or too quiet.")
    return mono, {"duration_seconds": duration, "source_sample_rate": source_rate, "rms": rms}


@lru_cache(maxsize=4)
def _mel_filter(config: AudioConfig) -> np.ndarray:
    return librosa.filters.mel(sr=config.sample_rate, n_fft=config.n_fft, n_mels=config.mel_bands)


def _stats(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return matrix.mean(axis=1), matrix.std(axis=1)


def extract_profiles(samples: np.ndarray, config: AudioConfig = CONFIG) -> dict[str, np.ndarray]:
    """Compute reference and expanded profiles from the same STFT."""
    magnitude = np.abs(librosa.stft(
        samples, n_fft=config.n_fft, win_length=config.window_length, hop_length=config.hop_length
    ))
    power = magnitude ** 2
    mel = _mel_filter(config) @ power
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=40)
    chroma = librosa.feature.chroma_stft(
        S=power, sr=config.sample_rate, n_fft=config.n_fft, tuning=0.0
    )
    reference = np.concatenate((mfcc.mean(axis=1), chroma.mean(axis=1), mel.mean(axis=1)))

    mfcc24 = mfcc[:24]
    delta = librosa.feature.delta(mfcc24)
    log_mel = librosa.power_to_db((mel[::2] + mel[1::2]) * 0.5)
    spectral = np.vstack((
        librosa.feature.spectral_centroid(S=magnitude, sr=config.sample_rate, n_fft=config.n_fft),
        librosa.feature.spectral_bandwidth(S=magnitude, sr=config.sample_rate, n_fft=config.n_fft),
        librosa.feature.spectral_rolloff(S=magnitude, sr=config.sample_rate, n_fft=config.n_fft),
        librosa.feature.spectral_flatness(S=power, power=1.0),
        librosa.feature.zero_crossing_rate(
            samples, frame_length=config.n_fft, hop_length=config.hop_length
        ),
        librosa.feature.rms(S=magnitude, frame_length=config.n_fft),
    ))
    expanded = np.concatenate((
        *_stats(mfcc24), *_stats(delta), *_stats(chroma), *_stats(log_mel), *_stats(spectral)
    ))
    return {
        "reference": reference.astype(np.float32, copy=False),
        "expanded": expanded.astype(np.float32, copy=False),
    }


def config_metadata(config: AudioConfig = CONFIG) -> dict:
    return {
        **asdict(config),
        "resampler": "soxr HQ",
        "channels": "arithmetic mono downmix",
        "normalization": "DC removal, retain amplitude",
        "window": "centered Hann",
        "chroma_tuning": 0.0,
        "feature_dimensions": FEATURE_SIZES,
    }
