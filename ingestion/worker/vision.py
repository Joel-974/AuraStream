"""
ingestion/worker/vision.py — Vision-Language Model (VLM) pipeline for disaster image captioning.

Uses local Ollama VLM (moondream) to analyze disaster images,
describe damage, stranded people/vehicles, floodwaters, or fire,
and return a concise, factual caption for multimodal intelligence extraction.
"""
from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
from typing import Tuple

import httpx

logger = logging.getLogger("aurastream.vision")

OLLAMA_BASE_URL = (
    os.environ.get("OLLAMA_URL") or os.environ.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434"
).rstrip("/")
VLM_MODEL = os.environ.get("VLM_MODEL", "moondream")
if VLM_MODEL.startswith("gemma3"):
    VLM_MODEL = "moondream"
VLM_PROMPT = "Describe this image in detail, noting any flooding, fire, collapsed structures, damaged vehicles, or hazards."


def encode_image_to_base64(image_path: str | Path) -> str:
    """Reads an image file and returns base64 encoded string."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def caption_image(
    image_path: str | Path,
    prompt: str = VLM_PROMPT,
    model: str = VLM_MODEL,
    timeout: float = 60.0,
) -> Tuple[str, str]:
    """
    Analyzes an image using the local VLM and returns (caption, model_name).
    """
    image_b64 = encode_image_to_base64(image_path)

    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False,
        "options": {
            "num_predict": 120,
            "temperature": 0.0,
        },
    }

    logger.info(f"Analyzing image {image_path} with VLM '{model}'...")
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload)
        resp.raise_for_status()
        data = resp.json()

    caption = data.get("response", "").strip()
    logger.info(f"VLM Caption generated ({model}): '{caption}'")
    return caption, model
