# extract_features.py

import numpy as np
import librosa


def extract_features(file_path: str,
                     n_mfcc: int = 40,
                     n_chroma: int = 12,
                     n_mels: int = 128) -> np.ndarray:
    """
    Load an audio file and compute MFCC + Chroma + Mel-Spectrogram features.
    Returns a 1D numpy array of fixed length:
        n_mfcc + n_chroma + n_mels  (40 + 12 + 128 = 180 by default)
    """
    # Load audio (mono), keep original sample rate
    y, sr = librosa.load(file_path, sr=None, mono=True)

    if y.size == 0:
        raise ValueError(f"Audio file {file_path} is empty.")

    # Short-time Fourier Transform for chroma
    stft = np.abs(librosa.stft(y))

    # MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfccs_mean = mfccs.mean(axis=1)

    # Chroma
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    chroma_mean = chroma.mean(axis=1)

    # Mel-spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_mean = mel.mean(axis=1)

    # Concatenate
    features = np.hstack([mfccs_mean, chroma_mean, mel_mean]).astype(np.float32)
    return features
