from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.routers import changes, detect, stream, train


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure directories exist
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    settings.datasets_dir.mkdir(parents=True, exist_ok=True)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="WhatISee",
    description="Real-time visual detection — objects, emotions, and hand gestures",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(detect.router, prefix="/api")
app.include_router(stream.router, prefix="/api")

app.include_router(train.router, prefix="/api")
app.include_router(changes.router, prefix="/api")



@app.get("/api/health")
async def health():
    return {"status": "ok", "models_dir": str(settings.models_dir)}
