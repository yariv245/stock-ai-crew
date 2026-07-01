import logging
import asyncio
import os
import requests
from fastapi import APIRouter, HTTPException, Depends
from asyncpg import Connection
import yfinance as yf

from models.schemas import RunRequest
from core.database import get_db_connection
from core.config import settings
from services.crew.crew import run_stock_analysis_crew
from services.risk_reward.pipeline import run_risk_reward_pipeline

logger = logging.getLogger(__name__)

router = APIRouter()

def validate_ticker(symbol: str) -> bool:
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1d")
        return not hist.empty
    except Exception as e:
        logger.warning(f"Error validating ticker symbol '{symbol}': {e}")
        return False

@router.post("/run")
async def run_analysis(req: RunRequest, db_conn: Connection = Depends(get_db_connection)):
    symbol = req.symbol.upper()
    logger.info(f"Starting analysis for {symbol}")
    if not validate_ticker(symbol):
        logger.warning(f"Aborting analysis for '{symbol}': symbol is invalid or has no data.")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ticker symbol '{symbol}'. No price data found."
        )
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, run_stock_analysis_crew, symbol)
        
        signal = result.get('signal', 'HOLD').upper()
        result = await run_risk_reward_pipeline(symbol, signal, result, db_conn=db_conn)
        
        logger.info(f"Completed analysis for {symbol}")
        return {"status": "success", "result": result}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error during analysis for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/run-watchlist")
async def run_watchlist(db_conn: Connection = Depends(get_db_connection)):
    logger.info("Starting analysis for watchlist")
    try:
        rows = await db_conn.fetch("SELECT symbol FROM watchlist")
        symbols = [row['symbol'] for row in rows]
            
        results = []
        loop = asyncio.get_running_loop()
        for sym in symbols:
            sym_upper = sym.upper()
            logger.info(f"Analyzing watchlist symbol: {sym_upper}")
            try:
                if not validate_ticker(sym_upper):
                    logger.warning(f"Skipping watchlist symbol '{sym_upper}': no price data found.")
                    results.append({"symbol": sym_upper, "status": "error", "error": f"No price data found for {sym_upper}"})
                    continue
                res = await loop.run_in_executor(None, run_stock_analysis_crew, sym_upper)
                
                signal = res.get('signal', 'HOLD').upper()
                res = await run_risk_reward_pipeline(sym_upper, signal, res, db_conn=db_conn)
                
                results.append({"symbol": sym_upper, "status": "success", "result": res})
            except Exception as e:
                logger.error(f"Failed analysis for {sym_upper}: {e}")
                results.append({"symbol": sym_upper, "status": "error", "error": str(e)})
                
        return {"status": "completed", "results": results}
    except Exception as e:
        logger.error(f"Watchlist execution failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
async def health_check():
    health_status = {"status": "ok", "postgres": "unknown", "ollama": "unknown"}
    
    # Check Postgres
    try:
        if settings.POSTGRES_URL:
            import asyncpg
            conn = await asyncpg.connect(settings.POSTGRES_URL)
            await conn.close()
            health_status["postgres"] = "connected"
        else:
            health_status["postgres"] = "not configured"
    except Exception as e:
        health_status["postgres"] = f"error: {str(e)}"
        health_status["status"] = "degraded"
        
    # Check Ollama
    try:
        response = requests.get(settings.OLLAMA_URL)
        if response.status_code == 200:
            health_status["ollama"] = "connected"
        else:
            health_status["ollama"] = f"error: status code {response.status_code}"
            health_status["status"] = "degraded"
    except Exception as e:
        health_status["ollama"] = f"error: {str(e)}"
        health_status["status"] = "degraded"
        
    return health_status
