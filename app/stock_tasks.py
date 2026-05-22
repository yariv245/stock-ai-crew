from crewai import Task
from pydantic import BaseModel, Field

class ReportOutput(BaseModel):
    symbol: str = Field(..., description="The stock symbol")
    report: str = Field(..., description="The final analysis text")
    sentiment: str = Field(..., description="Bullish, Bearish, or Neutral")
    signal: str = Field(..., description="BUY, SELL, or HOLD")
    confidence: float = Field(..., description="Confidence score between 0.0 and 1.0")

def research_task(agent, symbol: str) -> Task:
    return Task(
        description=(
            f"You MUST use your tools to gather real data for {symbol}. "
            f"Step 1: Call 'Get Current Price and Volume' with symbol='{symbol}'. "
            f"Step 2: Call 'Get Recent News Headlines' with symbol='{symbol}'. "
            f"Step 3: Call 'Get Basic Fundamentals' with symbol='{symbol}'. "
            f"Compile ALL tool outputs into your final answer. "
            f"Do NOT make up or estimate any numbers."
        ),
        expected_output=(
            f"Real market data for {symbol} with actual price, volume, "
            f"fundamentals, and news from the tools."
        ),
        agent=agent
    )

def analysis_task(agent, researcher_task: Task, symbol: str) -> Task:
    return Task(
        description=(f"Using the research provided, compute technical indicators for {symbol} "
                     "and analyze the overall trend. Determine support/resistance levels."),
        expected_output=f"A detailed technical and fundamental analysis of {symbol}.",
        agent=agent,
        context=[researcher_task]
    )

def report_task(agent, researcher_task: Task, analyst_task: Task, symbol: str) -> Task:
    return Task(
        description=(f"Synthesize the research and analysis for {symbol} into a clear investment report. "
                     "Extract the sentiment, determine the trading signal (BUY/SELL/HOLD), "
                     "and assign a confidence score (0.0-1.0). "
                     "Finally, you MUST use the Save Analysis Results tool to save this information to the database."),
        expected_output="A structured final report with sentiment, signal, and confidence.",
        agent=agent,
        context=[researcher_task, analyst_task],
        output_pydantic=ReportOutput
    )
