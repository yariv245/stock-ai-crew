import json
import logging
import asyncio
from asyncpg import Connection
from .metrics import calculate_all_metrics
from .llm import build_prompt, call_llm_sync
from .db import save_to_db

logger = logging.getLogger(__name__)

def format_risk_section(r: dict) -> str:
    payload = {
        "confidence":             r.get("confidence"),
        "current_price":          r.get("current_price"),
        "buy_price":              r.get("buy_price"),
        "take_profit":            r.get("sell_price") or r.get("atr_take_profit"),
        "stop_loss":              r.get("stop_loss") or r.get("atr_stop_loss"),
        "upside_downside_ratio":  r.get("upside_downside_ratio"),
        "atr":                    r.get("atr_14d_ewm"),
        "risk_level":             r.get("risk_level"),
        "sharpe_ratio":           r.get("sharpe_ratio"),
        "sortino_ratio":          r.get("sortino_ratio"),
        "max_drawdown":           f"{r.get('max_drawdown_pct')}% (worst: {r.get('worst_date')})",
        "var_95":                 f"{r.get('var_95_pct')}%",
        "cvar":                   f"{r.get('cvar_pct')}%",
        "rationale":              r.get("rationale", ""),
    }
    return json.dumps(payload, default=str)

async def run_risk_reward_pipeline(symbol: str, signal: str, result: dict, db_conn: Connection = None) -> dict:
    if signal.upper() not in ("BUY", "HOLD"):
        return result

    logger.info(f"🚀 [Pipeline] Starting risk/reward pipeline for {symbol} (signal={signal})")
    loop = asyncio.get_running_loop()

    try:
        metrics = await loop.run_in_executor(None, calculate_all_metrics, symbol)
    except Exception as exc:
        logger.error(f"❌ [Pipeline] Metric calculation failed for {symbol}: {exc}")
        return result

    try:
        crew_report = result.get("report", "")
        prompt = build_prompt(symbol, signal, metrics, crew_report)
        llm_output = await loop.run_in_executor(None, call_llm_sync, prompt)
    except Exception as exc:
        logger.error(f"❌ [Pipeline] LLM call failed for {symbol}: {exc}")
        llm_output = {
            "buy_price": None, "sell_price": None,
            "stop_loss": None, "rationale": "LLM call failed",
        }

    full_risk = {**metrics, **llm_output}

    if db_conn:
        await save_to_db(symbol, full_risk, db_conn)
    else:
        logger.warning(f"⚠️ [Pipeline] No db_conn provided, skipping DB save for {symbol}")

    risk_section = format_risk_section(full_risk)
    existing_report = result.get("report", "")
    result["report"] = f"{existing_report}\n\n--- Risk & Reward Analysis ---\n{risk_section}"
    result["risk_metrics"] = full_risk

    logger.info(f"✅ [Pipeline] Risk/reward pipeline complete for {symbol}")
    return result
