"""FastAPI application — entry point for RAG HSE Assistant API."""
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared resources at startup, clean up on shutdown."""
    logger.info("Starting RAG HSE API...")
    # create tables
    from src.storage.db_client import create_all_tables, ping
    create_all_tables()
    if ping():
        logger.info("PostgreSQL connected")
    else:
        logger.warning("PostgreSQL not available")
    yield
    logger.info("API shutting down")

app = FastAPI(
    title="RAG HSE Assistant API",
    version="1.0.0",
    description="REST API для RAG-ассистента ВШЭ",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
from src.api.routes import query, feedback, sources, jobs, evaluation, analytics, config

app.include_router(query.router, tags=["query"])
app.include_router(feedback.router, tags=["feedback"])
app.include_router(sources.router, tags=["sources"])
app.include_router(jobs.router, tags=["jobs"])
app.include_router(evaluation.router, tags=["evaluation"])
app.include_router(analytics.router, tags=["analytics"])
app.include_router(config.router, tags=["config"])

@app.get("/health")
async def health():
    from src.storage.db_client import ping
    return {"status": "ok", "db": ping()}