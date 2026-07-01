import json
import logging
from asyncpg import Connection

logger = logging.getLogger(__name__)

async def save_to_db(symbol: str, full_metrics: dict, conn: Connection) -> None:
    """Insert the complete risk profile (as JSON) into the risk_analysis table."""
    try:
        await conn.execute(
            "INSERT INTO risk_analysis (symbol, analysis, created_at) VALUES ($1, $2, NOW())",
            symbol,
            json.dumps(full_metrics),
        )
        logger.info(f"✅ [Pipeline] Risk analysis persisted to DB for {symbol}")
    except Exception as exc:
        logger.error(f"❌ [Pipeline] DB save failed for {symbol}: {exc}")
