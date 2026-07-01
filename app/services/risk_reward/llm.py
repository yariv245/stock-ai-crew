import os
import json
import logging
import requests
from core.config import settings

logger = logging.getLogger(__name__)

def build_prompt(symbol: str, signal: str, metrics: dict, crew_report: str = "") -> str:
    """
    Build a prompt that gives the AI all available data — the full crew
    analysis report (news, fundamentals, technicals, sentiment) plus pre-calculated
    risk metrics as reference — and lets the AI reason across everything to
    independently determine buy, sell, and stop-loss prices.
    """
    # Truncate crew report to fit context window safely (llama3.1:8b = ~8K tokens)
    max_context_chars = 3000
    if len(crew_report) > max_context_chars:
        crew_report = crew_report[:max_context_chars] + "\n[...report truncated]"

    report_block = ""
    if crew_report:
        report_block = (
            "FULL STOCK ANALYSIS REPORT:\n"
            "This report contains the research team's findings: recent news, "
            "fundamental data, technical indicators, sentiment, and trading signal.\n"
            "Use this as your PRIMARY source for understanding the stock's situation.\n"
            "═══════════════════════════════════════════════════\n"
            f"{crew_report}\n"
            "═══════════════════════════════════════════════════\n\n"
        )

    return (
        "You are a senior portfolio manager making a trade execution decision.\n"
        "You have been given a complete stock analysis report and pre-calculated "
        "risk metrics. Analyze ALL the data together and determine the optimal "
        "buy price, sell price (take-profit), and stop-loss price.\n\n"

        f"Stock: {symbol}\n"
        f"Analysis Signal: {signal}\n"
        f"Current Price: ${metrics.get('current_price', 0)}\n\n"

        f"{report_block}"

        "RISK REFERENCE DATA (pre-calculated from real market data):\n"
        f"  52-Week Price Range:     ${metrics.get('low_p10', 0)} (P10 low) — ${metrics.get('high_p90', 0)} (P90 high)\n"
        f"  ATR 14-day (EWM):        ${metrics.get('atr_14d_ewm', 0)} — daily volatility measure\n"
        f"  ATR Stop-Loss ref:       ${metrics.get('atr_stop_loss', 0)} ({metrics.get('atr_stop_pct', 0)}% below current)\n"
        f"  ATR Take-Profit ref:     ${metrics.get('atr_take_profit', 0)} ({metrics.get('atr_take_pct', 0)}% above current)\n"
        f"  Upside/Downside Ratio:   {metrics.get('upside_downside_ratio', 'N/A')} ({metrics.get('ud_interpretation', 'N/A')})\n"
        f"  Sharpe Ratio (1Y):       {metrics.get('sharpe_ratio', 'N/A')} — risk-adjusted return\n"
        f"  Sortino Ratio (1Y):      {metrics.get('sortino_ratio', 'N/A')} — downside-risk-adjusted return\n"
        f"  Max Drawdown (1Y):       {metrics.get('max_drawdown_pct', 0)}% on {metrics.get('worst_date', 'N/A')} "
        f"({metrics.get('days_in_drawdown', 0)} days in drawdown)\n"
        f"  VaR 95% (daily):         {metrics.get('var_95_pct', 0)}%\n"
        f"  CVaR (Exp. Shortfall):   {metrics.get('cvar_pct', 0)}%\n\n"

        "YOUR ANALYSIS TASK:\n"
        "Read the full report above and the risk data, then reason across all of it:\n"
        "- What does the recent news sentiment suggest about near-term direction?\n"
        "- Are technical indicators (RSI, MACD, Bollinger Bands) signaling "
        "overbought, oversold, or neutral?\n"
        "- Where are the key support and resistance levels?\n"
        "- How volatile is this stock (ATR, VaR, max drawdown)?\n"
        "- What is the risk/reward profile (Sharpe, Sortino, upside/downside ratio)?\n"
        "- Are there upcoming catalysts (earnings, product launches, regulatory events) "
        "in the report that should widen or tighten the trade range?\n\n"

        "Based on your analysis across ALL the data, choose:\n"
        "  buy_price  — the price you would enter a position at\n"
        "  sell_price — your target exit price (take-profit)\n"
        "  stop_loss  — the price where you cut losses\n"
        "  risk_level — \"low\", \"medium\", or \"high\" for this trade\n"
        "  confidence — 0.0 to 1.0, how confident you are in this trade\n"
        "  rationale  — 2-3 sentences explaining WHY you chose these prices, "
        "citing specific data points from the report and risk metrics\n\n"

        "RULES (must not be violated):\n"
        "  - stop_loss MUST be strictly less than buy_price\n"
        "  - sell_price MUST be strictly greater than buy_price\n"
        "  - All prices must be within the 52-week range shown above\n"
        "  - Your rationale must reference specific numbers or findings from the data\n\n"

        "Respond with ONLY valid JSON — no explanation, no markdown, no extra text:\n"
        '{"buy_price": 0.00, "sell_price": 0.00, "stop_loss": 0.00, '
        '"risk_level": "medium", "confidence": 0.75, '
        '"rationale": "your 2-3 sentence reasoning here"}'
    )

def call_llm_sync(prompt: str) -> dict:
    """
    POST directly to Ollama /api/generate with format='json' enforced.
    """
    model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    payload = {
        "model":   model,
        "prompt":  prompt,
        "format":  "json",
        "stream":  False,
        "options": {"temperature": 0.1, "num_predict": 512},
    }

    logger.info(f"🤖 [Pipeline] Calling Ollama ({model}) for trade price synthesis")
    response = requests.post(
        f"{settings.OLLAMA_URL}/api/generate",
        json=payload,
        timeout=120,
    )
    response.raise_for_status()

    raw_text = response.json().get("response", "{}")
    logger.debug(f"🤖 [Pipeline] LLM raw response: {raw_text[:400]}")

    _failed = {
        "buy_price":  None,
        "sell_price": None,
        "stop_loss":  None,
        "risk_level": None,
        "confidence": 0.0,
        "rationale":  "LLM synthesis unavailable",
    }

    try:
        parsed = json.loads(raw_text)
        result = {
            "buy_price":  round(float(parsed.get("buy_price",  0)), 2),
            "sell_price": round(float(parsed.get("sell_price", 0)), 2),
            "stop_loss":  round(float(parsed.get("stop_loss",  0)), 2),
            "risk_level": str(parsed.get("risk_level", "medium")).strip().lower(),
            "confidence": min(1.0, max(0.0, float(parsed.get("confidence", 0.5)))),
            "rationale":  str(parsed.get("rationale", "")).strip(),
        }

        # Post-hoc validation
        buy  = result["buy_price"]
        sell = result["sell_price"]
        stop = result["stop_loss"]
        if buy == 0 or sell == 0 or stop == 0 or not (stop < buy < sell):
            logger.warning(
                f"⚠️  [Pipeline] LLM output failed price constraint: "
                f"stop={stop}, buy={buy}, sell={sell}. Discarding."
            )
            return {**_failed, "rationale": "LLM output failed price validation (stop >= buy or buy >= sell)"}

        logger.info(
            f"✅ [Pipeline] LLM decided: buy=${buy}, sell=${sell}, stop=${stop}, "
            f"risk={result['risk_level']}, confidence={result['confidence']:.2f}"
        )
        return result

    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning(f"⚠️  [Pipeline] LLM JSON parse failed ({exc}). Raw: {raw_text[:200]}")
        return _failed
