import asyncio
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

from crew import run_stock_analysis_crew
from main import _run_risk_reward_if_needed

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", handlers=[logging.StreamHandler(sys.stdout)])

async def main():
    symbol = "AAPL"
    try:
        result = run_stock_analysis_crew(symbol)
        print("Result:", result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Exception: {repr(e)}")

if __name__ == "__main__":
    asyncio.run(main())
