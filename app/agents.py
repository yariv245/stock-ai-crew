import os
from crewai import Agent, LLM
from tools.market_tools import get_current_price_and_volume, get_recent_news, get_basic_fundamentals, get_technical_indicators
from tools.db_tools import save_analysis_results

def get_llm(model_env_var="OLLAMA_MODEL"):
    ollama_url = os.getenv("OLLAMA_URL", "http://192.168.0.135:11434")
    model_name = os.getenv(model_env_var, "llama3.1:8b")
    return LLM(model=f"ollama/{model_name}", base_url=ollama_url)

def create_researcher() -> Agent:
    return Agent(
        role="Senior Stock Market Researcher",
        goal="Gather comprehensive market data, news, and fundamentals for {symbol}.",
        backstory="An expert financial data aggregator with a keen eye for recent developments and market movements.",
        verbose=True,
        allow_delegation=False,
        max_iter=5,
        tools=[get_current_price_and_volume, get_recent_news, get_basic_fundamentals],
        llm=get_llm("OLLAMA_MODEL_FAST") # Uses fast model for data gathering
    )

def create_analyst() -> Agent:
    return Agent(
        role="Technical and Fundamental Analyst",
        goal="Analyze the research data and technical indicators for {symbol} to determine market trends.",
        backstory="A seasoned quantitative and qualitative analyst who combines technical indicators with fundamental news to predict price action.",
        verbose=True,
        allow_delegation=False,
        max_iter=5,
        tools=[get_technical_indicators],
        llm=get_llm("OLLAMA_MODEL") # Uses deep analysis model
    )

def create_reporter() -> Agent:
    return Agent(
        role="Investment Strategist and Reporter",
        goal="Synthesize research and analysis into a final report, extract sentiment/signal, and save to the database for {symbol}.",
        backstory="A concise, pragmatic investment strategist who provides clear BUY/HOLD/SELL signals and structured reports.",
        verbose=True,
        allow_delegation=False,
        max_iter=5,
        tools=[save_analysis_results],
        llm=get_llm("OLLAMA_MODEL") # Uses deep analysis model
    )
