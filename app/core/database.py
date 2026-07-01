import asyncpg
from typing import AsyncGenerator
from fastapi import HTTPException
import logging
from .config import settings

logger = logging.getLogger(__name__)

class Database:
    def __init__(self):
        self.pool = None

    async def connect(self):
        if not settings.POSTGRES_URL:
            logger.warning("POSTGRES_URL is missing, database features may fail.")
            return
        try:
            self.pool = await asyncpg.create_pool(settings.POSTGRES_URL)
            logger.info("Database pool created.")
        except Exception as e:
            logger.error(f"Failed to create database pool: {e}")
            raise

    async def disconnect(self):
        if self.pool:
            await self.pool.close()
            logger.info("Database pool closed.")

db = Database()

async def get_db_connection() -> AsyncGenerator[asyncpg.Connection, None]:
    if not db.pool:
        # Fallback to single connection if pool not initialized (e.g. tests)
        if not settings.POSTGRES_URL:
            raise HTTPException(status_code=500, detail="Database URL not configured")
        conn = await asyncpg.connect(settings.POSTGRES_URL)
        try:
            yield conn
        finally:
            await conn.close()
    else:
        async with db.pool.acquire() as connection:
            yield connection
