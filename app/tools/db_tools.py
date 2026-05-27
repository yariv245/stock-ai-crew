import os
import asyncpg
import asyncio
import logging
from pydantic import BaseModel, Field
from crewai.tools import tool

logger = logging.getLogger(__name__)

class SaveAnalysisArgs(BaseModel):
    symbol: str = Field(..., description="The stock ticker symbol (e.g., 'TSLA').")
    report: str = Field(..., description="The full analysis report text.")
    sentiment: str = Field(..., description="The sentiment, e.g., 'Bullish' or 'Bearish' or 'Neutral'.")
    signal: str = Field(..., description="The trading signal, e.g., 'BUY', 'HOLD', or 'SELL'.")
    confidence: float = Field(..., description="A confidence score between 0.0 and 1.0.")

class SaveRiskAnalysisArgs(BaseModel):
    symbol: str = Field(..., description="The stock ticker symbol (e.g., 'TSLA').")
    analysis: str = Field(..., description="The full compiled risk analysis text including tool outputs.")

def run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
        
    if loop and loop.is_running():
        # We're already inside an event loop, run in a separate thread
        import threading
        result = None
        exception = None
        def thread_worker():
            nonlocal result, exception
            try:
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                result = new_loop.run_until_complete(coro)
                new_loop.close()
            except Exception as e:
                exception = e
                
        t = threading.Thread(target=thread_worker)
        t.start()
        t.join()
        if exception:
            raise exception
        return result
    else:
        return asyncio.run(coro)

@tool("Save Analysis Results", args_schema=SaveAnalysisArgs)
def save_analysis_results(symbol: str, report: str, sentiment: str, signal: str, confidence: float) -> str:
    """Saves the final stock analysis report, sentiment, signal, and confidence to the PostgreSQL database. You MUST call this tool to persist the analysis."""
    logger.info(f"🔧 TOOL CALLED: save_analysis_results(symbol='{symbol}', sentiment='{sentiment}', signal='{signal}', confidence={confidence})")
    async def _save():
        try:
            postgres_url = os.getenv("POSTGRES_URL")
            if not postgres_url:
                logger.error("POSTGRES_URL environment variable is missing")
                return "POSTGRES_URL environment variable is missing"
            
            conn = await asyncpg.connect(postgres_url)
            try:
                await conn.execute(
                    '''
                    INSERT INTO analysis_results (symbol, report, sentiment, created_at)
                    VALUES ($1, $2, $3, NOW())
                    ''',
                    symbol, report, sentiment
                )
                
                await conn.execute(
                    '''
                    INSERT INTO signals (symbol, signal, confidence, created_at)
                    VALUES ($1, $2, $3, NOW())
                    ''',
                    symbol, signal, confidence
                )
            finally:
                await conn.close()
            logger.info(f"🔧 TOOL RESULT: Successfully saved results for {symbol} to database")
            return f"Successfully saved results for {symbol} to database."
        except Exception as e:
            logger.error(f"🔧 TOOL ERROR: save_analysis_results('{symbol}'): {e}")
            return f"Failed to save results for {symbol} to database: {str(e)}"

    return run_async(_save())

@tool("Save Risk Analysis Results", args_schema=SaveRiskAnalysisArgs)
def save_risk_analysis(symbol: str, analysis: str) -> str:
    """Saves the risk/reward analysis results to the PostgreSQL database. You MUST call this tool to persist risk metrics."""
    logger.info(f"🔧 TOOL CALLED: save_risk_analysis(symbol='{symbol}')")
    async def _save():
        try:
            postgres_url = os.getenv("POSTGRES_URL")
            if not postgres_url:
                logger.error("POSTGRES_URL environment variable is missing")
                return "POSTGRES_URL environment variable is missing"

            conn = await asyncpg.connect(postgres_url)
            try:
                await conn.execute(
                    '''
                    INSERT INTO risk_analysis (symbol, analysis, created_at)
                    VALUES ($1, $2, NOW())
                    ''',
                    symbol, analysis
                )
            finally:
                await conn.close()
            logger.info(f"🔧 TOOL RESULT: Successfully saved risk analysis for {symbol} to database")
            return f"Successfully saved risk analysis for {symbol} to database."
        except Exception as e:
            logger.error(f"🔧 TOOL ERROR: save_risk_analysis('{symbol}'): {e}")
            return f"Failed to save risk analysis for {symbol} to database: {str(e)}"

    return run_async(_save())
