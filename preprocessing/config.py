"""
Configuration for AuraStream Preprocessing & Feature Preparation (Module 2).
"""

import os
from pathlib import Path
from classification.config import RAW_DATA_DIR, CRISISMMD_TASKS, RANDOM_SEED

PREPROCESSING_VERSION = "1.0.0"
DEFAULT_RAW_DATA_DIR = Path(os.getenv("AURASTREAM_DATA_DIR", str(RAW_DATA_DIR)))
SUPPORTED_TASKS = CRISISMMD_TASKS
DEFAULT_RANDOM_SEED = RANDOM_SEED
