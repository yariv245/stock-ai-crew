import os
import logging
import sys
import yfinance as yf

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    logging.getLogger().setLevel(logging.INFO)
    logging.getLogger("crewai").setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

def setup_yfinance():
    yf.set_tz_cache_location("/tmp/yfinance_tz_cache")

class Settings:
    POSTGRES_URL: str = os.getenv("POSTGRES_URL", "")
    OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://192.168.0.135:11434")

settings = Settings()
