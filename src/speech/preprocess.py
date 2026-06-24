"""Speech audio preprocessing and feature extraction."""

from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np

from src.utils import AUDIO_SAMPLE_RATE, SER_EMOTIONS


def load_audio(path_or_bytes: str | bytes | Path, sr: int = AUDIO_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load audio from file path or bytes."""
    if isinstance(path_or_bytes, (str, Path)):
        y, rate = librosa.load(str(path_or_bytes), sr=sr, mono=True)
    else:
        y, rate = librosa.load(io.BytesIO(path_or_bytes), sr=sr, mono=True)
    return y, rate


def extract_mfcc(y: np.ndarray, sr: int = AUDIO_SAMPLE_RATE, n_mfcc: int = 40) -> np.ndarray:
    """Extract MFCC features; return mean vector."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    stacked = np.vstack([mfcc, delta, delta2])
    return np.mean(stacked, axis=1)


def extract_mel_spectrogram(y: np.ndarray, sr: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Return log-mel spectrogram (128 bins)."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    return librosa.power_to_db(mel, ref=np.max)


def extract_feature_vector(y: np.ndarray, sr: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Combined audio features for sklearn classifier."""
    mfcc_mean = extract_mfcc(y, sr)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1)
    contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr), axis=1)
    zcr = np.array([np.mean(librosa.feature.zero_crossing_rate(y))])
    rms = np.array([np.mean(librosa.feature.rms(y=y))])
    return np.concatenate([mfcc_mean, chroma, contrast, zcr, rms])


def trim_silence(y: np.ndarray, top_db: int = 25) -> np.ndarray:
    """Trim leading/trailing silence."""
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed if len(trimmed) > 0 else y


def pad_or_truncate(y: np.ndarray, duration_sec: float = 3.0, sr: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Pad or truncate to fixed length."""
    target = int(duration_sec * sr)
    if len(y) >= target:
        return y[:target]
    return np.pad(y, (0, target - len(y)))


def emotion_index_to_label(index: int) -> str:
    return SER_EMOTIONS[int(index)]
