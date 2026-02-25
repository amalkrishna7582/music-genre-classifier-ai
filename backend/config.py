"""
Configuration file for the music genre classification project.

You can modify these settings or override them using environment variables.
Paths are resolved relative to the project root (Music folder).
"""

import os

# Project root = Music folder (parent of backend/)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset configuration: use dataset inside the Music folder
# Your GTZAN data is in dataset/genres_original (blues/, classical/, etc.)
# Override with DATASET_PATH env var if your dataset is elsewhere
_DEFAULT_DATASET = os.path.join(_PROJECT_ROOT, 'dataset', 'genres_original')
DATASET_PATH = os.getenv('DATASET_PATH', _DEFAULT_DATASET)
if not os.path.isabs(DATASET_PATH):
    DATASET_PATH = os.path.join(_PROJECT_ROOT, DATASET_PATH)

# Model paths (saved in backend folder)
_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.getenv('MODEL_PATH', os.path.join(_BACKEND_DIR, 'model.pkl'))
LABEL_ENCODER_PATH = os.getenv('LABEL_ENCODER_PATH', os.path.join(_BACKEND_DIR, 'label_encoder.pkl'))

# Training configuration
TEST_SIZE = float(os.getenv('TEST_SIZE', '0.2'))
RANDOM_STATE = int(os.getenv('RANDOM_STATE', '42'))
N_JOBS = int(os.getenv('N_JOBS', '-1'))  # -1 means use all CPU cores

# Feature extraction configuration
SAMPLE_RATE = int(os.getenv('SAMPLE_RATE', '22050'))
MAX_DURATION = float(os.getenv('MAX_DURATION', '30'))  # seconds
