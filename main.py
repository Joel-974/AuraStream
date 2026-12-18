
from fastapi import FastAPI
from classification.ingestion_adapter import router
from preprocessing.router import router as preprocessing_router
from multimodal.router import router as multimodal_router

app = FastAPI(
    title="AuraStream",
    description="Multimodal Disaster Intelligence Platform",
    version="1.0.0"
)

app.include_router(router)
app.include_router(preprocessing_router)
app.include_router(multimodal_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to AuraStream",
        "status": "running"
    }
