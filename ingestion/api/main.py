"""
ingestion/api/main.py — FastAPI application entrypoint.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Load environment configuration
load_dotenv()

from authenticity.router import router as authenticity_router
from classification.ingestion_adapter import router as classification_router
from geospatial.api import router as geospatial_router, ws_manager
from ingestion.api.routes import router
from ingestion.api.webhooks import router as webhooks_router
from ingestion.bus import event_bus
from ingestion.db import get_engine
from ingestion.logging import setup_structured_logging
from preprocessing.router import router as preprocessing_router

setup_structured_logging(service_name="ingestion-api")
logger = logging.getLogger("aurastream.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management."""
    logger.info("AuraStream Ingestion API starting up...")
    # Initialize DB engine connection pool
    engine = get_engine()
    yield
    logger.info("AuraStream Ingestion API shutting down...")
    await ws_manager.stop_poller()
    await event_bus.close()
    await engine.dispose()


app = FastAPI(
    title="AuraStream Ingestion API",
    description="Fast and dumb ingestion layer for multi-channel disaster reports.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
app.include_router(webhooks_router)
app.include_router(geospatial_router)
app.include_router(preprocessing_router)
app.include_router(classification_router)
app.include_router(authenticity_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("ingestion.api.main:app", host="0.0.0.0", port=8000, reload=True)
