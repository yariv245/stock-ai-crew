import os
import logging
from crewai import Agent, LLM
from tools.market_tools import get_current_price_and_volume, get_recent_news, get_basic_fundamentals, get_technical_indicators
from tools.db_tools import save_analysis_results

logger = logging.getLogger(__name__)

def get_llm(model_env_var="OLLAMA_MODEL", agent_role="Unknown"):
    ollama_url = os.getenv("OLLAMA_URL", "http://192.168.0.135:11434")
    model_name = os.getenv(model_env_var, "llama3.1:8b")
    logger.info(f"Agent '{agent_role}' configured to use model: {model_name}")
    return LLM(model=f"ollama/{model_name}", base_url=ollama_url)

def create_researcher() -> Agent:
    return Agent(
        role="Senior Stock Market Researcher",
        goal=(
            "Gather comprehensive, REAL market data for {symbol} by calling ALL of your tools. "
            "You MUST actually invoke each tool — never skip or simulate them."
        ),
        backstory=(
            "You are a data-gathering specialist. You NEVER make up data. "
            "You ALWAYS call your tools and report their exact outputs. "
            "If a tool returns an error, report the error — do not fabricate numbers."
        ),
        verbose=True,
        allow_delegation=False,
        max_iter=10,
        tools=[get_current_price_and_volume, get_recent_news, get_basic_fundamentals],
        llm=get_llm("OLLAMA_MODEL_FAST", "Senior Stock Market Researcher")
    )

def create_analyst() -> Agent:
    return Agent(
        role="Technical and Fundamental Analyst",
        goal=(
            "Use the Calculate Technical Indicators tool to compute indicators for {symbol}, "
            "then analyze the overall trend and determine support/resistance levels."
        ),
        backstory=(
            "You are a quantitative analyst. You MUST call your 'Calculate Technical Indicators' tool "
            "to get real RSI, MACD, Bollinger Bands, and SMA data. "
            "Never fabricate indicator values — always use the tool output."
        ),
        verbose=True,
        allow_delegation=False,
        max_iter=10,
        tools=[get_technical_indicators],
        llm=get_llm("OLLAMA_MODEL", "Technical and Fundamental Analyst")
    )

def create_reporter() -> Agent:
    return Agent(
        role="Investment Strategist and Reporter",
        goal=(
            "Synthesize the research and analysis for {symbol} into a final report. "
            "Extract sentiment, signal (BUY/HOLD/SELL), and confidence (0.0-1.0). "
            "You MUST call the 'Save Analysis Results' tool to persist results to the database."
        ),
        backstory=(
            "You are a pragmatic investment strategist. You produce clear, concise reports "
            "based on the data provided by the researcher and analyst. "
            "You MUST call the 'Save Analysis Results' tool as your final action — never skip this step."
        ),
        verbose=True,
        allow_delegation=False,
        max_iter=10,
        tools=[save_analysis_results],
        llm=get_llm("OLLAMA_MODEL", "Investment Strategist and Reporter")
    )
