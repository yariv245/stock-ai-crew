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
            f"Step 1: Call the 'Get Current Price and Volume' tool with symbol='{symbol}'. "
            f"Step 2: Call the 'Get Recent News Headlines' tool with symbol='{symbol}'. "
            f"Step 3: Call the 'Get Basic Fundamentals' tool with symbol='{symbol}'. "
            f"Compile ALL tool outputs into your final answer. "
            f"Do NOT make up or estimate any numbers. "
            f"Do NOT say you cannot call tools — you CAN and MUST call them. "
            f"Do NOT apologize or explain limitations — just call the tools."
        ),
        expected_output=(
            f"Real market data for {symbol} containing: "
            f"1) The actual current stock price and volume from the tool. "
            f"2) Real recent news headlines from the tool. "
            f"3) Actual P/E ratio, market cap, and earnings date from the tool. "
            f"All numbers must come directly from tool outputs — no placeholders."
        ),
        agent=agent
    )

def analysis_task(agent, researcher_task: Task, symbol: str) -> Task:
    return Task(
        description=(
            f"Using the research provided, you MUST call the 'Calculate Technical Indicators' tool "
            f"with symbol='{symbol}' to compute RSI, MACD, Bollinger Bands, and SMAs. "
            f"Then analyze the overall trend and determine support/resistance levels. "
            f"Do NOT fabricate indicator values — use the tool output."
        ),
        expected_output=(
            f"A detailed technical analysis of {symbol} including real RSI, MACD, "
            f"Bollinger Bands, SMA values from the tool, plus trend analysis and "
            f"support/resistance levels."
        ),
        agent=agent,
        context=[researcher_task]
    )

def report_task(agent, researcher_task: Task, analyst_task: Task, symbol: str) -> Task:
    return Task(
        description=(
            f"Synthesize the research and analysis for {symbol} into a clear investment report. "
            f"Extract the sentiment (Bullish/Bearish/Neutral), determine the trading signal (BUY/SELL/HOLD), "
            f"and assign a confidence score (0.0-1.0) based on the data. "
            f"Finally, you MUST call the 'Save Analysis Results' tool with these exact arguments: "
            f"symbol='{symbol}', report=<your report text>, sentiment=<Bullish/Bearish/Neutral>, "
            f"signal=<BUY/SELL/HOLD>, confidence=<0.0-1.0>. "
            f"Do NOT skip the Save Analysis Results tool call."
        ),
        expected_output="A structured final report with sentiment, signal, and confidence.",
        agent=agent,
        context=[researcher_task, analyst_task],
        output_pydantic=ReportOutput
    )
