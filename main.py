import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from classification.ingestion_adapter import router
from database.session import reset_db_state
from ingestion.db import close_engine


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
DASHBOARD_FILE = PROJECT_ROOT / "templates" / "dashboard.html"
MODELS_DIR = PROJECT_ROOT / "models"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Schema is managed exclusively by Alembic migrations (no Base.metadata.create_all()).
    try:
        yield
    finally:
        await reset_db_state()
        await close_engine()


app = FastAPI(
    title="AuraStream",
    description="Multimodal Disaster Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)

# Preserve existing API routes
app.include_router(router)


@app.get("/")
def home():
    return {
        "message": "Welcome to AuraStream",
        "status": "running",
    }


# Legacy evaluation dashboard page (deprecated in favor of geospatial/static/dashboard.html)
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    if not DASHBOARD_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Dashboard HTML file not found",
        )

    return DASHBOARD_FILE.read_text(encoding="utf-8")


# Evaluation report API
@app.get("/api/v1/evaluation/{task}")
def get_evaluation_report(task: str):
    allowed_tasks = {"humanitarian", "informative"}

    if task not in allowed_tasks:
        raise HTTPException(
            status_code=404,
            detail="Evaluation report not found",
        )

    report_file = MODELS_DIR / f"evaluation_{task}.json"

    if not report_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation report has not been generated yet",
        )

    try:
        with report_file.open("r", encoding="utf-8") as file:
            return json.load(file)

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Evaluation report contains invalid JSON",
        )
