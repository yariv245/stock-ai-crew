from crewai import Crew, Process
from agents import create_researcher, create_analyst, create_reporter
from stock_tasks import research_task, analysis_task, report_task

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
        verbose=True
    )


    result = crew.kickoff(inputs={'symbol': symbol})
    
    raw_output = getattr(result, 'raw', str(result))
    placeholder_patterns = ['$ABC', '$XYZ', 'XXXXXXX', '[Headline', '[link to']
    has_placeholders = any(p in raw_output for p in placeholder_patterns)
    
    if has_placeholders:
        import logging
        logging.getLogger(__name__).warning(f"Analysis for {symbol} contains placeholder data — tools may not have been called!")
    
    if hasattr(result, 'pydantic') and result.pydantic:
        return result.pydantic.model_dump()
    elif hasattr(result, 'to_dict'):
        return result.to_dict()
    
    # Fallback if parsing fails
    return {
        "symbol": symbol,
        "report": getattr(result, 'raw', str(result)),
        "sentiment": "Unknown",
        "signal": "HOLD",
        "confidence": 0.0
    }
