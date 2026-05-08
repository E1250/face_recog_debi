from contextlib import asynccontextmanager
from fastapi import FastAPI
# from fastapi.middleware.cors import CORSMiddleware

from core.config import settings
from core.logger import logger
from api.routes import api_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("application_startup", app_name=settings.APP_NAME)
    # TODO: Load ML models here once
    yield
    logger.info("Backend Shutdown")


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    lifespan=lifespan,
)

# Middleware
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # Tighten in prod
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

app.include_router(api_router, prefix="/api/v1")


@app.get("/")
async def root():
    return {"message": "Face Recognizer Backend - Ready for realtime frames"}