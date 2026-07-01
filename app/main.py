from fastapi import FastAPI
from contextlib import asynccontextmanager
import logging

from core.config import setup_logging, setup_yfinance
from core.database import db
from api.routers import analysis

setup_logging()
setup_yfinance()

logger = logging.getLogger(__name__)
logger.info("FastAPI Stock Analysis CrewAI Service module loaded and logging initialized.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.connect()
    logger.info("Stock Analysis CrewAI Service has fully started up and is ready to accept requests.")
    yield
    await db.disconnect()

app = FastAPI(title="Stock Analysis CrewAI Service", lifespan=lifespan)

app.include_router(analysis.router, tags=["analysis"])
