import yfinance as yf
import pandas as pd
import pandas_ta as ta
import requests
import os
import logging
from datetime import datetime, timedelta
from crewai.tools import tool

logger = logging.getLogger(__name__)

@tool("Get Current Price and Volume")
def get_current_price_and_volume(symbol: str) -> str:
    """Gets the current stock price and trading volume for a given symbol. You MUST call this tool — do not skip it."""
    logger.info(f"🔧 TOOL CALLED: get_current_price_and_volume('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period="1d")
        if data.empty:
            logger.warning(f"No price data returned by yfinance for {symbol}")
            return f"No price data found for {symbol}"
        
        current_price = data['Close'].iloc[-1]
        volume = data['Volume'].iloc[-1]
        # Include the company name to prevent ticker misidentification
        company_name = ticker.info.get('shortName', symbol)
        result = f"Symbol: {symbol}\nCompany: {company_name}\nPrice: ${current_price:.2f}\nVolume: {volume:,}"
        logger.info(f"🔧 TOOL RESULT for {symbol}: Price=${current_price:.2f}, Volume={volume:,}")
        return result
    except Exception as e:
        logger.error(f"🔧 TOOL ERROR: get_current_price_and_volume('{symbol}'): {e}")
        return f"Error fetching price/volume for {symbol}: {str(e)}"

@tool("Get Recent News Headlines")
def get_recent_news(symbol: str) -> str:
    """Gets the 5 most recent news headlines for a given stock symbol using NewsAPI. You MUST call this tool — do not skip it."""
    logger.info(f"🔧 TOOL CALLED: get_recent_news('{symbol}')")
    try:
        api_key = os.getenv("NEWS_API_KEY")
        if not api_key:
            logger.error("NEWS_API_KEY environment variable not set")
            return "NEWS_API_KEY environment variable not set."

        # Only fetch news from the last 7 days to avoid stale articles
        from_date = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
        logger.info(f"🔧 TOOL: Fetching news for {symbol} from {from_date} onward")

        url = (
            f"https://newsapi.org/v2/everything"
            f"?q={symbol}"
            f"&from={from_date}"
            f"&sortBy=publishedAt"
            f"&pageSize=5"
            f"&language=en"
            f"&apiKey={api_key}"
        )
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        if data.get('status') != 'ok':
            msg = f"Error from NewsAPI: {data.get('message', 'Unknown error')}"
            logger.warning(f"🔧 TOOL WARNING: {msg}")
            return msg

        articles = data.get('articles', [])
        if not articles:
            logger.info(f"🔧 TOOL RESULT: No recent news found for {symbol} in the last 7 days")
            return f"No recent news found for {symbol} in the last 7 days."

        news_text = f"Recent News for {symbol} (last 7 days):\n"
        for i, article in enumerate(articles, 1):
            date = article.get('publishedAt', '')[:10]
            title = article.get('title', 'No title')
            description = article.get('description') or ''
            # Truncate description to keep context tight
            if description and len(description) > 150:
                description = description[:150] + '...'
            news_text += f"{i}. [{date}] {title}"
            if description:
                news_text += f"\n   {description}"
            news_text += "\n"

        logger.info(f"🔧 TOOL RESULT: Found {len(articles)} news articles for {symbol} (from {from_date})")
        return news_text
    except Exception as e:
        logger.error(f"🔧 TOOL ERROR: get_recent_news('{symbol}'): {e}")
        return f"Error fetching news for {symbol}: {str(e)}"

@tool("Get Basic Fundamentals")
def get_basic_fundamentals(symbol: str) -> str:
    """Gets basic fundamentals (P/E ratio, Market Cap, Earnings Date) for a symbol. You MUST call this tool — do not skip it."""
    logger.info(f"🔧 TOOL CALLED: get_basic_fundamentals('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        
        pe_ratio = info.get('trailingPE', 'N/A')
        market_cap = info.get('marketCap', 'N/A')
        company_name = info.get('shortName', symbol)
        
        calendar = ticker.calendar
        earnings_date = 'N/A'
        
        if calendar is not None:
            if isinstance(calendar, pd.DataFrame) and not calendar.empty and 'Earnings Date' in calendar.columns:
                earnings_date = calendar.iloc[0].get('Earnings Date', 'N/A')
            elif isinstance(calendar, dict):
                # In newer yfinance versions, calendar is a dict where values might be lists
                val = calendar.get('Earnings Date', 'N/A')
                if isinstance(val, list) and len(val) > 0:
                    earnings_date = val[0]
                else:
                    earnings_date = val
        
        result = f"Symbol: {symbol}\nCompany: {company_name}\nP/E Ratio: {pe_ratio}\nMarket Cap: {market_cap}\nEarnings Date: {earnings_date}"
        logger.info(f"🔧 TOOL RESULT for {symbol}: P/E={pe_ratio}, MarketCap={market_cap}")
        return result
    except Exception as e:
        logger.error(f"🔧 TOOL ERROR: get_basic_fundamentals('{symbol}'): {e}")
        return f"Error fetching fundamentals for {symbol}: {str(e)}"

@tool("Calculate Technical Indicators")
def get_technical_indicators(symbol: str) -> str:
    """Calculates RSI, MACD, Bollinger Bands, and SMAs for a symbol. You MUST call this tool — do not skip it."""
    logger.info(f"🔧 TOOL CALLED: get_technical_indicators('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="1y")
        if df.empty:
            logger.warning(f"No historical data for {symbol}")
            return f"No historical data to calculate indicators for {symbol}"
            
        # Calculate RSI
        df.ta.rsi(length=14, append=True)
        # Calculate MACD
        df.ta.macd(fast=12, slow=26, signal=9, append=True)
        # Calculate Bollinger Bands
        df.ta.bbands(length=20, std=2, append=True)
        # Calculate SMAs
        df.ta.sma(length=50, append=True)
        df.ta.sma(length=200, append=True)
        
        last_row = df.iloc[-1]
        
        rsi_14 = last_row.get('RSI_14', 'N/A')
        macd = last_row.get('MACD_12_26_9', 'N/A')
        macd_signal = last_row.get('MACDs_12_26_9', 'N/A')
        bb_lower = last_row.get('BBL_20_2.0', 'N/A')
        bb_mid = last_row.get('BBM_20_2.0', 'N/A')
        bb_upper = last_row.get('BBU_20_2.0', 'N/A')
        sma_50 = last_row.get('SMA_50', 'N/A')
        sma_200 = last_row.get('SMA_200', 'N/A')
        
        # Calculate basic support and resistance based on recent high/low
        recent_data = df.tail(20)
        support = recent_data['Low'].min()
        resistance = recent_data['High'].max()
        
        result = (f"Technical Indicators for {symbol}:\n"
                f"RSI (14): {rsi_14}\n"
                f"MACD: {macd} (Signal: {macd_signal})\n"
                f"Bollinger Bands: Lower={bb_lower}, Mid={bb_mid}, Upper={bb_upper}\n"
                f"SMA 50: {sma_50}\n"
                f"SMA 200: {sma_200}\n"
                f"Recent Support: {support}\n"
                f"Recent Resistance: {resistance}")
        logger.info(f"🔧 TOOL RESULT for {symbol}: RSI={rsi_14}, MACD={macd}, Support={support}, Resistance={resistance}")
        return result
    except Exception as e:
        logger.error(f"🔧 TOOL ERROR: get_technical_indicators('{symbol}'): {e}")
        return f"Error calculating technical indicators for {symbol}: {str(e)}"
