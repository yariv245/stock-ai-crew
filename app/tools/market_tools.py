import yfinance as yf
import pandas as pd
import pandas_ta as ta
import requests
import os
from crewai.tools import tool

@tool("Get Current Price and Volume")
def get_current_price_and_volume(symbol: str) -> str:
    """Gets the current stock price and trading volume for a given symbol."""
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period="1d")
        if data.empty:
            return f"No price data found for {symbol}"
        
        current_price = data['Close'].iloc[-1]
        volume = data['Volume'].iloc[-1]
        return f"Symbol: {symbol}\nPrice: ${current_price:.2f}\nVolume: {volume}"
    except Exception as e:
        return f"Error fetching price/volume for {symbol}: {str(e)}"

@tool("Get Recent News Headlines")
def get_recent_news(symbol: str) -> str:
    """Gets the 5 most recent news headlines for a given stock symbol using NewsAPI."""
    try:
        api_key = os.getenv("NEWS_API_KEY")
        if not api_key:
            return "NEWS_API_KEY environment variable not set."
        
        url = f"https://newsapi.org/v2/everything?q={symbol}&sortBy=publishedAt&pageSize=5&apiKey={api_key}"
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        
        if data.get('status') != 'ok':
            return f"Error from NewsAPI: {data.get('message', 'Unknown error')}"
            
        articles = data.get('articles', [])
        if not articles:
            return f"No recent news found for {symbol}."
            
        news_text = "Recent News:\n"
        for i, article in enumerate(articles, 1):
            news_text += f"{i}. {article.get('title')} ({article.get('publishedAt')[:10]})\n"
            
        return news_text
    except Exception as e:
        return f"Error fetching news for {symbol}: {str(e)}"

@tool("Get Basic Fundamentals")
def get_basic_fundamentals(symbol: str) -> str:
    """Gets basic fundamentals (P/E ratio, Market Cap, Earnings Date) for a symbol."""
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        
        pe_ratio = info.get('trailingPE', 'N/A')
        market_cap = info.get('marketCap', 'N/A')
        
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
                
        return f"Symbol: {symbol}\nP/E Ratio: {pe_ratio}\nMarket Cap: {market_cap}\nEarnings Date: {earnings_date}"
    except Exception as e:
        return f"Error fetching fundamentals for {symbol}: {str(e)}"

@tool("Calculate Technical Indicators")
def get_technical_indicators(symbol: str) -> str:
    """Calculates RSI, MACD, Bollinger Bands, and SMAs for a symbol."""
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="1y")
        if df.empty:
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
        
        return (f"Technical Indicators for {symbol}:\n"
                f"RSI (14): {rsi_14}\n"
                f"MACD: {macd} (Signal: {macd_signal})\n"
                f"Bollinger Bands: Lower={bb_lower}, Mid={bb_mid}, Upper={bb_upper}\n"
                f"SMA 50: {sma_50}\n"
                f"SMA 200: {sma_200}\n"
                f"Recent Support: {support}\n"
                f"Recent Resistance: {resistance}")
    except Exception as e:
        return f"Error calculating technical indicators for {symbol}: {str(e)}"
