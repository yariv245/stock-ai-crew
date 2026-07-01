import os
import logging
from crewai import Agent, LLM
from .tools.market_tools import get_current_price_and_volume, get_recent_news, get_basic_fundamentals, get_technical_indicators
from .tools.db_tools import save_analysis_results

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
            "You are a data-gathering specialist with direct access to live market tools. "
            "You NEVER make up data — you ALWAYS call your tools and report their EXACT outputs. "
            "If a tool returns an error, report the error — do not fabricate numbers. "
            "IMPORTANT: Do NOT narrate or describe tool calls. Do NOT write 'Calling tool...' or "
            "'Response from API:' or simulate JSON responses. "
            "Just invoke the tool directly and use its real output."
        ),
        verbose=True,
        allow_delegation=False,
        max_iter=10,
        tools=[get_current_price_and_volume, get_recent_news, get_basic_fundamentals],
        llm=get_llm("OLLAMA_MODEL", "Senior Stock Market Researcher")
    )

def create_analyst() -> Agent:
    return Agent(
        role="Technical and Fundamental Analyst",
        goal=(
            "Use the Calculate Technical Indicators tool to compute real indicators for {symbol}, "
            "then analyze the overall trend and determine support/resistance levels."
        ),
        backstory=(
            "You are a quantitative analyst with direct tool access. "
            "You MUST call your 'Calculate Technical Indicators' tool to get real RSI, MACD, "
            "Bollinger Bands, and SMA data — never fabricate or simulate indicator values. "
            "IMPORTANT: Do NOT narrate or describe your tool call. Do NOT write 'Calling tool...' "
            "or show JSON function-call syntax. Just invoke the tool and use its real output. "
            "When analyzing RSI: oversold is RSI < 30, overbought is RSI > 70. "
            "Support levels are BELOW current price, resistance levels are ABOVE current price."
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
            "Synthesize the research and analysis for {symbol} into a final investment report. "
            "Signal MUST be exactly one of: BUY, SELL, or HOLD — no other values. "
            "Sentiment MUST be exactly one of: Bullish, Bearish, or Neutral. "
            "You MUST call the 'Save Analysis Results' tool to persist results to the database."
        ),
        backstory=(
            "You are a pragmatic investment strategist who produces clear, concise reports "
            "based on the data provided by the researcher and analyst. "
            "CRITICAL: signal must be BUY, SELL, or HOLD only — never 'long', 'short', or anything else. "
            "CRITICAL: report must contain the actual analysis text — never just a dash or empty string. "
            "You MUST call the 'Save Analysis Results' tool as your final action — never skip this step. "
            "Do NOT narrate your actions. Do NOT describe what you are about to do. Just do it."
        ),
        verbose=True,
        allow_delegation=False,
        max_iter=10,
        tools=[save_analysis_results],
        llm=get_llm("OLLAMA_MODEL", "Investment Strategist and Reporter")
    )
