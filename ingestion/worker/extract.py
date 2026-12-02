"""
ingestion/worker/extract.py — Disaster intelligence field extractor using Ollama.

Hard rules enforced:
  - Constrained JSON output using Ollama's `format` JSON-schema option.
  - Temperature = 0.
  - LLM never decides severity; only extracts factual fields.
  - Stores model name and prompt version on every extraction.
  - Untrusted LLM output validation using Pydantic v2.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

import httpx
from pydantic import BaseModel, Field

from shared.schemas import IncidentType

logger = logging.getLogger("aurastream.worker.extract")

PROMPT_VERSION = os.environ.get("PROMPT_VERSION", "v1")
DEFAULT_LLM = os.environ.get("LLM_MODEL", "qwen2.5:1.5b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")

EXTRACTION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "is_report": {
            "type": "boolean",
            "description": "True if describing a real emergency, hazard, or disaster event; False otherwise.",
        },
        "incident_type": {
            "type": "string",
            "enum": [
                "flood",
                "fire",
                "landslide",
                "accident",
                "building_collapse",
                "medical",
                "other",
                "none",
            ],
            "description": "Incident classification. Must be 'none' if is_report is false.",
        },
        "location_text": {
            "type": ["string", "null"],
            "description": "Specific street, neighborhood, landmark, or city mentioned in the message, or null.",
        },
        "people_affected": {
            "type": ["integer", "null"],
            "description": "Explicit number of people injured, trapped, or displaced, or null if unknown.",
        },
        "urgency_cues": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific keywords indicating urgency (e.g. 'trapped', 'rising fast', 'help', 'submerged').",
        },
        "language": {
            "type": ["string", "null"],
            "description": "ISO language code (e.g. 'en', 'hi', 'es'), or null if unknown.",
        },
    },
    "required": [
        "is_report",
        "incident_type",
        "location_text",
        "people_affected",
        "urgency_cues",
        "language",
    ],
}

SYSTEM_PROMPT = """You are an automated disaster-intelligence information extraction engine.
Your task is to extract factual structured fields from disaster reports.

Rules:
1. Do NOT evaluate or invent severity levels. Only extract explicitly mentioned factual attributes.
2. If the message is NOT describing a disaster, emergency, or hazard, set is_report=false and incident_type="none".
3. Extract exact location names into location_text if mentioned.
4. Extract only numbers explicitly stated for people_affected. If none mentioned, return null.
5. Extract urgency keywords into urgency_cues.
6. Return only the requested JSON."""


class RawExtraction(BaseModel):
    is_report: bool
    incident_type: IncidentType = IncidentType.none
    location_text: Optional[str] = None
    people_affected: Optional[int] = None
    urgency_cues: list[str] = Field(default_factory=list)
    language: Optional[str] = None


async def extract_details(
    text: str,
    *,
    model: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[RawExtraction, str, str]:
    """
    Extracts structured fields from raw text using Ollama with JSON schema constraints.
    Returns: (RawExtraction, model_name, prompt_version)
    """
    active_model = model or os.environ.get("LLM_MODEL", DEFAULT_LLM)
    prompt = f"Extract disaster intelligence fields from this message:\n\n{text}"

    payload = {
        "model": active_model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "format": EXTRACTION_JSON_SCHEMA,
        "stream": False,
        "options": {
            "temperature": 0.0,
        },
    }

    url = f"{OLLAMA_URL}/api/generate"
    close_client = False
    if client is None:
        client = httpx.AsyncClient(timeout=60.0)
        close_client = True

    try:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
        raw_content = data.get("response", "{}")

        # Parse JSON and validate against Pydantic schema
        parsed_json = json.loads(raw_content)
        validated = RawExtraction.model_validate(parsed_json)
        return validated, active_model, PROMPT_VERSION

    except Exception as exc:
        logger.error(f"Extraction failed using model '{active_model}': {exc}", exc_info=True)
        raise
    finally:
        if close_client:
            await client.aclose()
