"""
Model training script for music genre classification.

Uses 3-second segmentation: each audio file yields multiple segment feature
vectors, each with the same label. This increases training samples and
often improves accuracy.

1. Load dataset: one feature vector per segment; label duplicated per segment.
2. Normalize with StandardScaler (fit on train only).
3. Train SVC (RBF kernel) with 5-fold CV.
4. Save model, label_encoder, scaler.
"""

import os
import numpy as np
import pickle
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import warnings

warnings.filterwarnings("ignore")

from feature_extraction import extract_features, get_feature_vector_size
from config import (
    DATASET_PATH,
    MODEL_PATH,
    LABEL_ENCODER_PATH,
    TEST_SIZE,
    RANDOM_STATE,
    N_JOBS,
)

SCALER_PATH = os.path.join(os.path.dirname(MODEL_PATH), "scaler.pkl")
N_FOLDS = 5


def load_dataset(dataset_path: str) -> tuple:
    """
    Load dataset with 3-second segmentation.

    For each audio file, extract multiple segment feature vectors and
    append each with the same genre label. Returns (features, labels)
    with one row per segment.
    """
    features = []
    labels = []

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset path not found: {dataset_path}\n"
            f"Please set DATASET_PATH environment variable or update the path in config."
        )

    print(f"Loading dataset from: {dataset_path}")
    print(f"Segment duration: 3 seconds")
    print(f"Expected feature vector size: {get_feature_vector_size()}")

    genre_folders = [
        d
        for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ]
    genre_folders.sort()

    if not genre_folders:
        raise ValueError(f"No genre folders found in {dataset_path}")

    print(f"Found {len(genre_folders)} genres: {genre_folders}")

    for genre in genre_folders:
        genre_path = os.path.join(dataset_path, genre)
        audio_files = [f for f in os.listdir(genre_path) if f.endswith(".wav")]

        if not audio_files:
            print(f"Warning: No .wav files found in {genre_path}")
            continue

        print(f"Processing {genre}: {len(audio_files)} files")

        for audio_file in audio_files:
            audio_path = os.path.join(genre_path, audio_file)
            segment_vectors = extract_features(audio_path)

            if segment_vectors is None:
                print(f"Warning: Failed to extract features from {audio_file}")
                continue

            for vec in segment_vectors:
                features.append(vec)
                labels.append(genre)

    if not features:
        raise ValueError(
            "No features extracted. Please check your dataset and audio files."
        )

    features = np.array(features)
    labels = np.array(labels)
    print(f"\nTotal segments: {len(features)}")
    print(f"Feature vector size: {features.shape[1]}")

    return features, labels


def train_model(features: np.ndarray, labels: np.ndarray) -> tuple:
    """
    Normalize features, train SVC, and evaluate with 5-fold CV.

    Returns:
        Tuple of (model, label_encoder, scaler, X_test, y_test, y_pred)
    """
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    print(f"\nLabel encoding:")
    for i, genre in enumerate(label_encoder.classes_):
        print(f"  {genre}: {i}")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        encoded_labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=encoded_labels,
    )

    print(f"\nTrain set: {X_train.shape[0]} segments")
    print(f"Test set: {X_test.shape[0]} segments")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        random_state=RANDOM_STATE,
    )

    print(f"\nRunning {N_FOLDS}-fold cross-validation on training set...")
    cv_scores = cross_val_score(
        model, X_train_scaled, y_train, cv=N_FOLDS, n_jobs=N_JOBS
    )
    print(
        f"CV accuracy (mean ± std): {cv_scores.mean():.4f} (± {cv_scores.std():.4f})"
    )
    print(f"Per-fold CV accuracy: {[f'{s:.4f}' for s in cv_scores]}")

    print("\nTraining SVC on full training set...")
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nConfusion Matrix:")
    cm = confusion_matrix(
        y_test, y_pred, labels=np.arange(len(label_encoder.classes_))
    )
    print(cm)
    print("\nClassification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=label_encoder.classes_
        )
    )

    return model, label_encoder, scaler, X_test_scaled, y_test, y_pred


def save_artifacts(model: SVC, label_encoder: LabelEncoder, scaler: StandardScaler):
    """Save model, label encoder, and scaler to disk."""
    try:
        backend_dir = os.path.dirname(MODEL_PATH)
        if backend_dir:
            os.makedirs(backend_dir, exist_ok=True)

        with open(MODEL_PATH, "wb") as f:
            pickle.dump(model, f)
        print(f"\nModel saved to: {MODEL_PATH}")

        with open(LABEL_ENCODER_PATH, "wb") as f:
            pickle.dump(label_encoder, f)
        print(f"Label encoder saved to: {LABEL_ENCODER_PATH}")

        joblib.dump(scaler, SCALER_PATH)
        print(f"Scaler saved to: {SCALER_PATH}")

    except Exception as e:
        raise Exception(f"Error saving artifacts: {str(e)}")


def main():
    """Main training pipeline."""
    try:
        features, labels = load_dataset(DATASET_PATH)
        model, label_encoder, scaler, _, _, _ = train_model(features, labels)
        save_artifacts(model, label_encoder, scaler)
        print("\n✓ Training completed successfully!")
    except Exception as e:
        print(f"\n✗ Error during training: {str(e)}")
        raise


if __name__ == "__main__":
    main()
