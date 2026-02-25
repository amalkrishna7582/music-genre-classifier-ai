"""
Feature extraction module for music genre classification.

Uses 3-second segmentation: each audio file is split into fixed-length
segments; one feature vector is extracted per segment.

Features per segment:
- 20 MFCC: mean + std
- Spectral centroid: mean + std
- ZCR: mean + std
- Chroma: mean + std
- Tempo
- Spectral rolloff and bandwidth: mean + std
"""

import librosa
import numpy as np
import os
from typing import List, Optional, Tuple
from config import SAMPLE_RATE

# Segment length in seconds (only full segments are used; shorter remainder is ignored)
SEGMENT_DURATION = 3  # seconds

N_MFCC = 20


def _scalar(x) -> float:
    """Ensure value is a scalar float (avoids inhomogeneous shape errors)."""
    return float(np.atleast_1d(x).flat[0])


def _extract_features_from_buffer(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract the standard feature vector from a single audio buffer
    (e.g. one 3-second segment). Same 73 features as before.
    """
    features = []

    # 1. MFCC: 20 coefficients, mean and std over time
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)
    features.extend([_scalar(v) for v in mfcc_mean])
    features.extend([_scalar(v) for v in mfcc_std])

    # 2. Spectral centroid: mean and std
    spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    features.append(_scalar(np.mean(spectral_centroids)))
    features.append(_scalar(np.std(spectral_centroids)))

    # 3. Zero-crossing rate: mean and std
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    features.append(_scalar(np.mean(zcr)))
    features.append(_scalar(np.std(zcr)))

    # 4. Chroma: mean and std per pitch class
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    chroma_std = np.std(chroma, axis=1)
    features.extend([_scalar(v) for v in chroma_mean])
    features.extend([_scalar(v) for v in chroma_std])

    # 5. Tempo
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    features.append(_scalar(tempo))

    # 6. Spectral rolloff: mean and std
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    features.append(_scalar(np.mean(rolloff)))
    features.append(_scalar(np.std(rolloff)))

    # 7. Spectral bandwidth: mean and std
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    features.append(_scalar(np.mean(bandwidth)))
    features.append(_scalar(np.std(bandwidth)))

    return np.array(features, dtype=np.float64)


def extract_features(audio_path: str, sr: int = None) -> Optional[List[np.ndarray]]:
    """
    Extract one feature vector per 3-second segment from an audio file.

    - Loads audio at sample_rate=22050.
    - Splits into non-overlapping SEGMENT_DURATION-second segments.
    - Segments shorter than SEGMENT_DURATION are ignored.
    - Returns a list of feature vectors (one per segment), or None on error.
    """
    try:
        if sr is None:
            sr = SAMPLE_RATE

        # Load full audio (no duration cap so we get all full segments)
        y, sr = librosa.load(audio_path, sr=sr)

        segment_samples = int(SEGMENT_DURATION * sr)
        n_segments = len(y) // segment_samples

        if n_segments == 0:
            return []

        result = []
        for i in range(n_segments):
            start = i * segment_samples
            end = start + segment_samples
            y_seg = y[start:end]
            vec = _extract_features_from_buffer(y_seg, sr)
            result.append(vec)

        return result

    except Exception as e:
        print(f"Error extracting features from {audio_path}: {str(e)}")
        return None


def get_feature_vector_size() -> int:
    """Return the expected feature vector size (for logging)."""
    return N_MFCC * 2 + 2 + 2 + 12 * 2 + 1 + 2 + 2


def extract_features_batch(
    audio_paths: list, sr: int = None
) -> Tuple[List[np.ndarray], list]:
    """
    Extract segment features from multiple audio files.

    Returns:
        Tuple of (flat list of segment feature vectors, list of source paths per segment).
    """
    all_vectors = []
    valid_paths = []
    for audio_path in audio_paths:
        segment_vectors = extract_features(audio_path, sr)
        if segment_vectors:
            all_vectors.extend(segment_vectors)
            valid_paths.extend([audio_path] * len(segment_vectors))
    return all_vectors, valid_paths
