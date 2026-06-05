import asyncio
import logging
import sys

logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)

import yfinance as yf

async def main():
    ticker = yf.Ticker("AAPL")
    hist = ticker.history(period="1d")
    print(hist)

asyncio.run(main())
