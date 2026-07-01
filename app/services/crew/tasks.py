from crewai import Task
from pydantic import BaseModel, Field


class ReportOutput(BaseModel):
    symbol: str = Field(..., description="The stock symbol")
    report: str = Field(..., description="The final analysis text — must be a real paragraph, not empty or a dash")
    sentiment: str = Field(..., description="Must be exactly: Bullish, Bearish, or Neutral")
    signal: str = Field(..., description="Must be exactly: BUY, SELL, or HOLD")
    confidence: float = Field(..., description="Confidence score between 0.0 and 1.0")


def research_task(agent, symbol: str) -> Task:
    return Task(
        description=(
            f"Gather real market data for {symbol} using your tools. "
            f"Step 1: Call the 'Get Current Price and Volume' tool with symbol='{symbol}'. "
            f"Step 2: Call the 'Get Recent News Headlines' tool with symbol='{symbol}'. "
            f"Step 3: Call the 'Get Basic Fundamentals' tool with symbol='{symbol}'. "
            f"Compile ALL tool outputs into your final answer. "
            f"RULES: Do NOT make up or estimate any numbers. "
            f"Do NOT write 'Calling tool...' or simulate a tool response — just invoke it. "
            f"Do NOT show JSON function-call syntax. "
            f"Do NOT apologize or explain limitations. Just call the tools and report real outputs."
        ),
        expected_output=(
            f"Real market data for {symbol} containing: "
            f"1) The actual current stock price and volume from the tool. "
            f"2) Real recent news headlines (last 7 days) from the tool. "
            f"3) Actual P/E ratio, market cap, and earnings date from the tool. "
            f"All numbers must come directly from tool outputs — no placeholders, no narration."
        ),
        agent=agent
    )


def analysis_task(agent, researcher_task: Task, symbol: str) -> Task:
    return Task(
        description=(
            f"Using the research provided, call the 'Calculate Technical Indicators' tool "
            f"with symbol='{symbol}' to compute RSI, MACD, Bollinger Bands, and SMAs. "
            f"Then analyze the overall trend and determine support/resistance levels. "
            f"RULES: Do NOT fabricate indicator values — use the real tool output. "
            f"Do NOT write 'Calling tool...' or simulate a response. Just invoke the tool. "
            f"RSI interpretation: < 30 = oversold, > 70 = overbought, 30-70 = neutral. "
            f"Support = price levels BELOW current price. Resistance = price levels ABOVE current price."
        ),
        expected_output=(
            f"Technical analysis of {symbol} with real RSI, MACD, Bollinger Bands, "
            f"SMA values from the tool, plus trend direction and accurate support/resistance levels."
        ),
        agent=agent,
        context=[researcher_task]
    )


def report_task(agent, researcher_task: Task, analyst_task: Task, symbol: str) -> Task:
    return Task(
        description=(
            f"Synthesize the research and analysis for {symbol} into a clear investment report. "
            f"Write 3-5 sentences summarizing the key findings (price, news, technicals). "
            f"Extract the sentiment and determine the trading signal based on the data. "
            f"Assign a confidence score (0.0-1.0). "
            f"Finally, call the 'Save Analysis Results' tool with these exact arguments: "
            f"symbol='{symbol}', report=<your report text>, sentiment=<Bullish/Bearish/Neutral>, "
            f"signal=<BUY/SELL/HOLD>, confidence=<0.0-1.0>. "
            f"RULES: signal MUST be exactly BUY, SELL, or HOLD — never 'short', 'long', or any other value. "
            f"sentiment MUST be exactly Bullish, Bearish, or Neutral. "
            f"report MUST contain the actual analysis text — not a dash, not empty. "
            f"Do NOT skip the Save Analysis Results tool call."
        ),
        expected_output=(
            f"A structured investment report for {symbol} with: "
            f"a real multi-sentence report, "
            f"sentiment (Bullish/Bearish/Neutral), "
            f"signal (BUY/SELL/HOLD only), "
            f"and confidence (0.0-1.0)."
        ),
        agent=agent,
        context=[researcher_task, analyst_task],
        output_pydantic=ReportOutput
    )
