"""Configuration, dataset URLs, and license metadata for Authenticity Verification."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_CRISISMDD_DIR = RAW_DATA_DIR / "crisismmd_v2"
RAW_CRISISMDD_HUMANITARIAN_DIR = RAW_DATA_DIR / "humanitarian"
RAW_PHEME_DIR = RAW_DATA_DIR / "pheme"
PROCESSED_AUTH_DIR = DATA_DIR / "processed" / "authenticity"
MANIFESTS_DIR = PROJECT_ROOT / "authenticity" / "manifests"

RANDOM_SEED = 42

DATASET_LICENSES = {
    "crisismmd_v2": {
        "name": "CrisisMMD v2.0",
        "license": "CC BY-NC-SA 4.0",
        "permitted_use": "Non-commercial academic research with attribution; raw tweet text subject to Twitter/X terms.",
        "url": "https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz",
        "hf_url": "https://huggingface.co/datasets/QCRI/CrisisMMD/resolve/main",
    },
    "pheme_9event": {
        "name": "PHEME Dataset for Rumour Detection and Veracity Classification (9-Event)",
        "license": "CC-BY 4.0",
        "permitted_use": "Academic research with attribution; raw tweet text subject to Twitter/X ownership.",
        "doi_url": "https://doi.org/10.6084/m9.figshare.6392078",
        "figshare_api": "https://api.figshare.com/v2/articles/6392078",
    },
}

MIN_IMAGE_WIDTH = 64
MIN_IMAGE_HEIGHT = 64
PHASH_MAX_HAMMING_DISTANCE = 4
