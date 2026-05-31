"""
risk_reward_pipeline.py
=======================
Deterministic "Pre-Calculate & Prompt" pipeline replacing the agentic mini-crew.

Flow
----
  Phase 1 : Single yfinance fetch (1Y + slice for 3M — one network call)
  Phase 2 : Pure-Python metric calculations — no LLM involved
  Phase 3 : Structured prompt construction with all metrics pre-injected
  Phase 4 : Direct Ollama API call with format="json" enforcement
  Phase 5 : Async PostgreSQL save + structured result returned
"""

import os
import json
import logging
import asyncio
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import asyncpg

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Single Data Fetch
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_history(symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download 1-year daily history once and derive the 3-month window from it.
    Returns (hist_1y, hist_3m) where hist_3m is the last ~63 trading days.
    """
    ticker = yf.Ticker(symbol)
    hist_1y = ticker.history(period="1y")
    if hist_1y.empty:
        raise ValueError(f"No historical data available for '{symbol}'")
    hist_3m = hist_1y.iloc[-63:]   # ≈ 3 calendar months of trading days
    return hist_1y, hist_3m


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Deterministic Metric Calculations
# ─────────────────────────────────────────────────────────────────────────────

def _get_risk_free_rate() -> float:
    """Fetch the 10-year US Treasury yield as the risk-free rate (fallback 2%)."""
    try:
        tnx = yf.Ticker("^TNX")
        hist = tnx.history(period="5d")
        if not hist.empty:
            rate = float(hist["Close"].iloc[-1]) / 100
            if 0.0 < rate < 0.15:
                return rate
    except Exception:
        pass
    return 0.02


def _calc_upside_downside(hist_1y: pd.DataFrame) -> dict:
    current = float(hist_1y["Close"].iloc[-1])
    high_p90 = float(hist_1y["High"].quantile(0.90))
    low_p10  = float(hist_1y["Low"].quantile(0.10))
    upside   = high_p90 - current
    downside = current  - low_p10

    if downside <= 0:
        ratio          = None
        interpretation = "incalculable"
    else:
        ratio          = round(upside / downside, 2)
        interpretation = "favorable" if ratio > 1.5 else "moderate" if ratio > 1.0 else "unfavorable"

    return {
        "current_price":          round(current, 2),
        "upside_downside_ratio":  ratio,
        "ud_interpretation":      interpretation,
        "high_p90":               round(high_p90, 2),
        "low_p10":                round(low_p10, 2),
    }


def _calc_atr_levels(hist_3m: pd.DataFrame, risk_reward_ratio: float = 2.0) -> dict:
    """ATR-based stop-loss and take-profit using EWM(14) smoothing."""
    high_low    = hist_3m["High"] - hist_3m["Low"]
    high_close  = np.abs(hist_3m["High"] - hist_3m["Close"].shift())
    low_close   = np.abs(hist_3m["Low"]  - hist_3m["Close"].shift())
    true_range  = np.max(np.vstack([high_low, high_close, low_close]).T, axis=1)
    atr         = float(pd.Series(true_range).ewm(span=14).mean().iloc[-1])
    current     = float(hist_3m["Close"].iloc[-1])

    raw_stop = current - 2 * atr
    if raw_stop <= 0:
        stop_loss     = round(current * 0.90, 2)
        stop_loss_pct = 10.0
    else:
        stop_loss     = round(raw_stop, 2)
        stop_loss_pct = round((2 * atr / current) * 100, 1)

    take_profit     = round(current + (risk_reward_ratio * 2 * atr), 2)
    take_profit_pct = round((risk_reward_ratio * 2 * atr / current) * 100, 1)

    return {
        "atr_14d_ewm":    round(atr, 2),
        "atr_stop_loss":  stop_loss,
        "atr_stop_pct":   stop_loss_pct,
        "atr_take_profit":  take_profit,
        "atr_take_pct":   take_profit_pct,
    }


def _calc_sharpe(hist_1y: pd.DataFrame, rfr: float) -> dict:
    daily_returns  = hist_1y["Close"].pct_change().dropna()
    excess         = daily_returns - (rfr / 252)
    std            = float(np.std(excess))
    sharpe         = round(float(np.mean(excess)) / std * np.sqrt(252), 2) if std > 0 else None
    return {
        "sharpe_ratio":      sharpe,
        "risk_free_rate_pct": round(rfr * 100, 2),
    }


def _calc_sortino(hist_1y: pd.DataFrame, rfr: float) -> dict:
    daily_returns = hist_1y["Close"].pct_change().dropna()
    target        = rfr / 252
    downside_rets = daily_returns[daily_returns < target]
    dd            = float(np.std(downside_rets))
    sortino       = round((float(daily_returns.mean()) - target) / dd * np.sqrt(252), 2) if dd > 0 else None
    return {"sortino_ratio": sortino}


def _calc_max_drawdown(hist_1y: pd.DataFrame) -> dict:
    cummax      = hist_1y["Close"].cummax()
    drawdown    = (hist_1y["Close"] - cummax) / cummax
    max_dd      = round(float(drawdown.min()) * 100, 1)
    worst_date  = drawdown.idxmin().strftime("%Y-%m-%d")
    days_in_dd  = int((drawdown < 0).sum())
    return {
        "max_drawdown_pct": max_dd,
        "worst_date":       worst_date,
        "days_in_drawdown": days_in_dd,
    }


def _calc_var(hist_1y: pd.DataFrame, confidence: float = 0.95) -> dict:
    daily_returns = hist_1y["Close"].pct_change().dropna()
    threshold     = daily_returns.quantile(1 - confidence)
    var           = round(float(threshold) * 100, 2)
    cvar          = round(float(daily_returns[daily_returns <= threshold].mean()) * 100, 2)
    return {
        "var_95_pct":  var,
        "cvar_pct":    cvar,
    }


def _calculate_all_metrics(symbol: str) -> dict:
    """
    Phase 1 + 2: One network call, six deterministic calculations.
    Returns a flat dict of all risk metrics.
    """
    logger.info(f"📊 [Pipeline] Fetching 1Y history for {symbol} (single call)")
    hist_1y, hist_3m = _fetch_history(symbol)
    rfr = _get_risk_free_rate()

    metrics: dict = {"symbol": symbol}
    metrics.update(_calc_upside_downside(hist_1y))
    metrics.update(_calc_atr_levels(hist_3m))
    metrics.update(_calc_sharpe(hist_1y, rfr))
    metrics.update(_calc_sortino(hist_1y, rfr))
    metrics.update(_calc_max_drawdown(hist_1y))
    metrics.update(_calc_var(hist_1y))

    logger.info(f"✅ [Pipeline] All metrics calculated for {symbol}: {list(metrics.keys())}")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — Prompt Construction
# ─────────────────────────────────────────────────────────────────────────────

def _build_prompt(symbol: str, signal: str, metrics: dict) -> str:
    """
    Inject all pre-calculated metrics into a tight prompt.
    The LLM's only job is to synthesize buy/sell/stop prices + a one-line rationale.
    """
    return (
        f"You are a quantitative risk analyst. All data has been pre-calculated for you.\n"
        f"Stock: {symbol} | Signal: {signal}\n\n"
        f"PRE-CALCULATED METRICS:\n"
        f"  Current Price:          ${metrics['current_price']}\n"
        f"  ATR (14d EWM):          {metrics['atr_14d_ewm']}\n"
        f"  ATR Stop-Loss:          ${metrics['atr_stop_loss']} ({metrics['atr_stop_pct']}% below current)\n"
        f"  ATR Take-Profit:        ${metrics['atr_take_profit']} ({metrics['atr_take_pct']}% above current)\n"
        f"  Upside/Downside Ratio:  {metrics['upside_downside_ratio']} ({metrics['ud_interpretation']})\n"
        f"  52W P90 High:           ${metrics['high_p90']}\n"
        f"  52W P10 Low:            ${metrics['low_p10']}\n"
        f"  Sharpe Ratio (1Y):      {metrics['sharpe_ratio']}\n"
        f"  Sortino Ratio (1Y):     {metrics['sortino_ratio']}\n"
        f"  Max Drawdown (1Y):      {metrics['max_drawdown_pct']}% (on {metrics['worst_date']})\n"
        f"  VaR 95% (daily):        {metrics['var_95_pct']}%\n"
        f"  CVaR (Expected Shortfall): {metrics['cvar_pct']}%\n\n"
        f"TASK: Based ONLY on the metrics above, determine the optimal entry, exit, and stop-loss prices.\n"
        f"Use the ATR-based levels as your primary reference, adjusted if the upside/downside ratio warrants it.\n\n"
        f"Respond with ONLY valid JSON — no explanation, no markdown, no extra text:\n"
        f'{{"buy_price": <number>, "sell_price": <number>, "stop_loss": <number>, "rationale": "<one sentence max>"}}'
    )


# ─────────────────────────────────────────────────────────────────────────────
# Phase 4 — Direct Ollama Call (no CrewAI overhead)
# ─────────────────────────────────────────────────────────────────────────────

def _call_llm_sync(prompt: str) -> dict:
    """
    POST directly to Ollama /api/generate with format='json' enforced.
    temperature=0.1 keeps answers consistent and deterministic.
    Returns a dict with: buy_price, sell_price, stop_loss, rationale.
    """
    ollama_url = os.getenv("OLLAMA_URL", "http://192.168.0.135:11434")
    model      = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

    payload = {
        "model":   model,
        "prompt":  prompt,
        "format":  "json",
        "stream":  False,
        "options": {"temperature": 0.1, "num_predict": 256},
    }

    logger.info(f"🤖 [Pipeline] Calling Ollama ({model}) for trade price synthesis")
    response = requests.post(
        f"{ollama_url}/api/generate",
        json=payload,
        timeout=120,
    )
    response.raise_for_status()

    raw_text = response.json().get("response", "{}")
    logger.debug(f"🤖 [Pipeline] LLM raw response: {raw_text[:300]}")

    try:
        parsed = json.loads(raw_text)
        return {
            "buy_price":  round(float(parsed.get("buy_price",  0)), 2),
            "sell_price": round(float(parsed.get("sell_price", 0)), 2),
            "stop_loss":  round(float(parsed.get("stop_loss",  0)), 2),
            "rationale":  str(parsed.get("rationale", "")).strip(),
        }
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning(f"⚠️  [Pipeline] LLM JSON parse failed ({exc}). Raw: {raw_text[:200]}")
        return {
            "buy_price":  None,
            "sell_price": None,
            "stop_loss":  None,
            "rationale":  "LLM synthesis unavailable",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Phase 5 — Async DB Save
# ─────────────────────────────────────────────────────────────────────────────

async def _save_to_db(symbol: str, full_metrics: dict) -> None:
    """Insert the complete risk profile (as JSON) into the risk_analysis table."""
    postgres_url = os.getenv("POSTGRES_URL")
    if not postgres_url:
        logger.warning("[Pipeline] POSTGRES_URL not set — skipping risk analysis DB save")
        return
    try:
        conn = await asyncpg.connect(postgres_url)
        try:
            await conn.execute(
                "INSERT INTO risk_analysis (symbol, analysis, created_at) VALUES ($1, $2, NOW())",
                symbol,
                json.dumps(full_metrics),
            )
        finally:
            await conn.close()
        logger.info(f"✅ [Pipeline] Risk analysis persisted to DB for {symbol}")
    except Exception as exc:
        logger.error(f"❌ [Pipeline] DB save failed for {symbol}: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Output Formatting
# ─────────────────────────────────────────────────────────────────────────────

def _format_risk_section(r: dict) -> str:
    """
    Produce a clean, structured text block that message_mapper.py can render.
    The block is JSON-serialised so parse_risk_json_block() in the bot picks
    it up and renders the Trade Plan / Risk Metrics sections.
    """
    # Build the JSON payload that message_mapper expects
    payload = {
        # ── Trade Plan keys (picked up by trade_plan_keys set in mapper) ──
        "current_price":          r.get("current_price"),
        "upside_downside_ratio":  r.get("upside_downside_ratio"),
        "atr":                    r.get("atr_14d_ewm"),
        "stop_loss":              r.get("stop_loss") or r.get("atr_stop_loss"),
        "take_profit":            r.get("sell_price") or r.get("atr_take_profit"),
        "buy_price":              r.get("buy_price"),
        "rationale":              r.get("rationale", ""),

        # ── Risk Metrics keys (picked up by risk_metrics_keys set in mapper) ──
        "sharpe_ratio":           r.get("sharpe_ratio"),
        "sortino_ratio":          r.get("sortino_ratio"),
        "max_drawdown":           f"{r.get('max_drawdown_pct')}% (worst: {r.get('worst_date')})",
        "var_95":                 f"{r.get('var_95_pct')}%",
        "cvar":                   f"{r.get('cvar_pct')}%",
    }
    return json.dumps(payload, default=str)


# ─────────────────────────────────────────────────────────────────────────────
# Public Entry Point
# ─────────────────────────────────────────────────────────────────────────────

async def run_risk_reward_pipeline(symbol: str, signal: str, result: dict) -> dict:
    """
    Drop-in replacement for the old _run_risk_reward_if_needed mini-crew.

    Only runs for BUY / HOLD signals.
    Returns the mutated result dict with:
      - result['report']        appended with a structured Risk & Reward section
      - result['risk_metrics']  the full flat metrics dict (for callers that want raw data)
    """
    if signal.upper() not in ("BUY", "HOLD"):
        return result

    logger.info(f"🚀 [Pipeline] Starting risk/reward pipeline for {symbol} (signal={signal})")
    loop = asyncio.get_running_loop()

    # ── Phase 1 + 2: deterministic, no LLM ──────────────────────────────────
    try:
        metrics = await loop.run_in_executor(None, _calculate_all_metrics, symbol)
    except Exception as exc:
        logger.error(f"❌ [Pipeline] Metric calculation failed for {symbol}: {exc}")
        return result

    # ── Phase 3 + 4: single direct LLM call ─────────────────────────────────
    try:
        prompt     = _build_prompt(symbol, signal, metrics)
        llm_output = await loop.run_in_executor(None, _call_llm_sync, prompt)
    except Exception as exc:
        logger.error(f"❌ [Pipeline] LLM call failed for {symbol}: {exc}")
        llm_output = {
            "buy_price": None, "sell_price": None,
            "stop_loss": None, "rationale": "LLM call failed",
        }

    full_risk = {**metrics, **llm_output}

    # ── Phase 5: async DB save ───────────────────────────────────────────────
    await _save_to_db(symbol, full_risk)

    # ── Assemble report section ──────────────────────────────────────────────
    risk_section  = _format_risk_section(full_risk)
    existing_report = result.get("report", "")
    result["report"]       = f"{existing_report}\n\n--- Risk & Reward Analysis ---\n{risk_section}"
    result["risk_metrics"] = full_risk

    logger.info(f"✅ [Pipeline] Risk/reward pipeline complete for {symbol}")
    return result
