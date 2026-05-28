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
]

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

def run_stock_analysis_crew(symbol: str) -> dict:
    """Assembles and runs the CrewAI pipeline for the given symbol."""
    researcher = create_researcher()
    analyst = create_analyst()
    reporter = create_reporter()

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
            f"⚠️ Analysis for {symbol} contains placeholder/fabricated data — "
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
        return result_dict
    elif hasattr(result, 'to_dict'):
        return result.to_dict()
    
    # Fallback if parsing fails
    logger.warning(f"⚠️ Could not parse structured output for {symbol}, using fallback")
    return {
        "symbol": symbol,
        "report": getattr(result, 'raw', str(result)),
        "sentiment": "Unknown",
        "signal": "HOLD",
        "confidence": 0.0
    }
