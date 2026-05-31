import os
import asyncpg
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from crew import run_stock_analysis_crew
from crewai import Crew, Process
from risk_reward_agent import create_risk_reward_agent
from risk_reward_tasks import create_risk_reward_task
import logging
import sys

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

# Ensure the root logger and specific libraries are set to correct levels
logging.getLogger().setLevel(logging.INFO)
logging.getLogger("crewai").setLevel(logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)
logger.info("FastAPI Stock Analysis CrewAI Service module loaded and logging initialized.")

app = FastAPI(title="Stock Analysis CrewAI Service")

@app.on_event("startup")
async def startup_event():
    logger.info("Stock Analysis CrewAI Service has fully started up and is ready to accept requests.")

class RunRequest(BaseModel):
    symbol: str

async def get_db_connection():
    postgres_url = os.getenv("POSTGRES_URL")
    if not postgres_url:
        raise ValueError("POSTGRES_URL environment variable is missing")
    return await asyncpg.connect(postgres_url)

async def _run_risk_reward_if_needed(symbol: str, result: dict) -> dict:
    """Run the risk/reward Mini-Crew if the signal is BUY or HOLD."""
    signal = result.get('signal', 'HOLD').upper()
    if signal not in ('BUY', 'HOLD'):
        return result

    logger.info(f"Signal for {symbol} is {signal} — running risk/reward analysis")
    risk_agent = create_risk_reward_agent()
    risk_task = create_risk_reward_task(risk_agent, symbol)
    risk_crew = Crew(
        agents=[risk_agent],
        tasks=[risk_task],
        process=Process.sequential,
        verbose=True,
        memory=False,  # Disable Redis-backed memory to avoid connection errors
    )
    risk_result = await risk_crew.kickoff_async(inputs={'symbol': symbol})

    raw = getattr(risk_result, 'raw', str(risk_result))
    if hasattr(risk_result, 'pydantic') and risk_result.pydantic:
        parsed = risk_result.pydantic.model_dump()
        risk_text = parsed.get('analysis', raw)
    else:
        risk_text = raw

    report = result.get('report', '')
    result['report'] = f"{report}\n\n--- Risk & Reward Analysis ---\n{risk_text}"
    logger.info(f"Risk/reward analysis appended for {symbol}")
    return result

def validate_ticker(symbol: str) -> bool:
    """Validate if a ticker is valid and has historical price data."""
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1d")
        return not hist.empty
    except Exception as e:
        logger.warning(f"Error validating ticker symbol '{symbol}': {e}")
        return False

@app.post("/run")
async def run_analysis(req: RunRequest):
    symbol = req.symbol.upper()
    logger.info(f"Starting analysis for {symbol}")
    if not validate_ticker(symbol):
        logger.warning(f"Aborting analysis for '{symbol}': symbol is invalid or has no data.")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ticker symbol '{symbol}'. No price data found. Please verify the stock symbol."
        )
    try:
        # Run crew synchronous kickoff in thread pool to not block asyncio loop
        import asyncio
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, run_stock_analysis_crew, symbol)
        result = await _run_risk_reward_if_needed(symbol, result)
        logger.info(f"Completed analysis for {symbol}")
        return {"status": "success", "result": result}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during analysis for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/run-watchlist")
async def run_watchlist():
    logger.info("Starting analysis for watchlist")
    try:
        conn = await get_db_connection()
        try:
            rows = await conn.fetch("SELECT symbol FROM watchlist")
            symbols = [row['symbol'] for row in rows]
        finally:
            await conn.close()
            
        results = []
        import asyncio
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
                res = await _run_risk_reward_if_needed(sym_upper, res)
                results.append({"symbol": sym_upper, "status": "success", "result": res})
            except Exception as e:
                logger.error(f"Failed analysis for {sym_upper}: {e}")
                results.append({"symbol": sym_upper, "status": "error", "error": str(e)})
                
        return {"status": "completed", "results": results}
    except Exception as e:
        logger.error(f"Watchlist execution failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    health_status = {"status": "ok", "postgres": "unknown", "ollama": "unknown"}
    
    # Check Postgres
    try:
        conn = await get_db_connection()
        await conn.close()
        health_status["postgres"] = "connected"
    except Exception as e:
        health_status["postgres"] = f"error: {str(e)}"
        health_status["status"] = "degraded"
        
    # Check Ollama
    try:
        import requests
        ollama_url = os.getenv("OLLAMA_URL", "http://192.168.0.135:11434")
        response = requests.get(ollama_url)
        if response.status_code == 200:
            health_status["ollama"] = "connected"
        else:
            health_status["ollama"] = f"error: status code {response.status_code}"
            health_status["status"] = "degraded"
    except Exception as e:
        health_status["ollama"] = f"error: {str(e)}"
        health_status["status"] = "degraded"
        
    return health_status
