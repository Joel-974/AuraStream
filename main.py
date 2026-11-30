
from contextlib import asynccontextmanager
from fastapi import FastAPI
from classification.ingestion_adapter import router
from database.session import init_db, reset_db_state


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    try:
        yield
    finally:
        reset_db_state()


app = FastAPI(
    title="AuraStream",
    description="Multimodal Disaster Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/")
def home():
    return {
        "message": "Welcome to AuraStream",
        "status": "running"
    }
