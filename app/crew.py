import logging
import re
from crewai import Crew, Process
from agents import create_researcher, create_analyst, create_reporter
from stock_tasks import research_task, analysis_task, report_task

logger = logging.getLogger(__name__)

# Patterns that indicate tools were NOT called and the LLM fabricated or refused
PLACEHOLDER_PATTERNS = [
    '$ABC', '$XYZ', 'XXXXXXX', '[Headline', '[link to',
    '$[', '[current_price]', '[trading_volume]',
    'hypothetically', 'hypothetical',
    "I'm sorry", "I'm unable", "unable to execute",
    "can't pull live data", "cannot call", "cannot execute",
    "my current capabilities", "knowledge cutoff",
    "$X per share", "X.XX",
    "predefined scenarios", "fictional functions",
    "[pe_ratio", "[market_cap", "[reported_earning",
    # Narration patterns — LLM describing tool calls instead of making them
    "Calling tool...", "calling tool...",
    "Response from `get_", "Response from `calculate_",
    "JSON for this function call",
    "function call with its proper arguments",
    "here is a function call",
    "Tool Response:",
]

# Maps non-standard signal values the LLM might produce to valid ones
_SIGNAL_ALIASES = {
    "long":        "BUY",
    "strong buy":  "BUY",
    "buy":         "BUY",
    "short":       "SELL",
    "strong sell": "SELL",
    "sell":        "SELL",
    "hold":        "HOLD",
    "neutral":     "HOLD",
    "watch":       "HOLD",
}

# Maps non-standard sentiment values to valid ones
_SENTIMENT_ALIASES = {
    "bullish":  "Bullish",
    "bearish":  "Bearish",
    "neutral":  "Neutral",
    "positive": "Bullish",
    "negative": "Bearish",
}

def _has_placeholder_data(raw_output: str) -> bool:
    """Check if the output contains signs that tools were not actually called."""
    output_lower = raw_output.lower()
    for pattern in PLACEHOLDER_PATTERNS:
        if pattern.lower() in output_lower:
            return True
    # Check for bracket placeholders like [something_here]
    if re.search(r'\[\w+_\w+\]', raw_output):
        return True
    return False

def _normalize_signal(signal: str) -> str:
    """Normalize signal to BUY / SELL / HOLD. Defaults to HOLD if unrecognized."""
    normalized = _SIGNAL_ALIASES.get(signal.strip().lower())
    if normalized:
        return normalized
    upper = signal.strip().upper()
    if upper in ("BUY", "SELL", "HOLD"):
        return upper
    logger.warning(f"⚠️ Unrecognized signal value '{signal}' — defaulting to HOLD")
    return "HOLD"

def _normalize_sentiment(sentiment: str) -> str:
    """Normalize sentiment to Bullish / Bearish / Neutral."""
    normalized = _SENTIMENT_ALIASES.get(sentiment.strip().lower())
    if normalized:
        return normalized
    title = sentiment.strip().title()
    if title in ("Bullish", "Bearish", "Neutral"):
        return title
    logger.warning(f"⚠️ Unrecognized sentiment value '{sentiment}' — defaulting to Neutral")
    return "Neutral"

def _validate_report(report: str, symbol: str) -> str:
    """
    Ensure the report has real content. Returns the report if valid,
    or an empty string if it's a placeholder/dash/empty.
    """
    if not report or report.strip() in ("-", "—", "N/A", "n/a", "none", "None"):
        logger.warning(
            f"⚠️ Reporter produced an empty/placeholder report for {symbol} "
            f"(value='{report}'). Report will be empty in output."
        )
        return ""
    return report.strip()

def run_stock_analysis_crew(symbol: str) -> dict:
    """Assembles and runs the CrewAI pipeline for the given symbol."""
    researcher = create_researcher()
    analyst    = create_analyst()
    reporter   = create_reporter()

    task1 = research_task(researcher, symbol)
    task2 = analysis_task(analyst, task1, symbol)
    task3 = report_task(reporter, task1, task2, symbol)

    crew = Crew(
        agents=[researcher, analyst, reporter],
        tasks=[task1, task2, task3],
        process=Process.sequential,
        verbose=True,
        memory=False,  # Disable Redis-backed memory to avoid connection errors
    )

    result = crew.kickoff(inputs={'symbol': symbol})

    raw_output = getattr(result, 'raw', str(result))

    if _has_placeholder_data(raw_output):
        logger.warning(
            f"⚠️ Analysis for {symbol} contains placeholder/fabricated data or tool-narration — "
            f"tools may not have been called! The model may not support function calling."
        )

    if hasattr(result, 'pydantic') and result.pydantic:
        result_dict = result.pydantic.model_dump()

        # Ensure the symbol matches what was requested (prevents LLY -> LYFT mixups)
        if result_dict.get('symbol', '').upper() != symbol.upper():
            logger.warning(
                f"⚠️ Symbol mismatch: requested '{symbol}' but output has '{result_dict.get('symbol')}'. "
                f"Correcting to '{symbol}'."
            )
            result_dict['symbol'] = symbol

        # Normalize signal — reject aliases like 'short', 'long', etc.
        raw_signal = result_dict.get('signal', 'HOLD')
        result_dict['signal'] = _normalize_signal(raw_signal)
        if result_dict['signal'] != raw_signal:
            logger.warning(f"⚠️ Signal normalized: '{raw_signal}' → '{result_dict['signal']}'")

        # Normalize sentiment capitalization
        raw_sentiment = result_dict.get('sentiment', 'Neutral')
        result_dict['sentiment'] = _normalize_sentiment(raw_sentiment)
        if result_dict['sentiment'] != raw_sentiment:
            logger.warning(f"⚠️ Sentiment normalized: '{raw_sentiment}' → '{result_dict['sentiment']}'")

        # Validate report is not empty or a placeholder
        result_dict['report'] = _validate_report(result_dict.get('report', ''), symbol)

        return result_dict

    elif hasattr(result, 'to_dict'):
        return result.to_dict()

    # Fallback if parsing fails
    logger.warning(f"⚠️ Could not parse structured output for {symbol}, using fallback")
    return {
        "symbol":     symbol,
        "report":     "",
        "sentiment":  "Neutral",
        "signal":     "HOLD",
        "confidence": 0.0
    }
