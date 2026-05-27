import yfinance as yf
import numpy as np
import logging
from pydantic import BaseModel, Field
from crewai.tools import tool

logger = logging.getLogger(__name__)

class SymbolArgs(BaseModel):
    symbol: str = Field(..., description="The stock ticker symbol (e.g., 'TSLA').")

@tool("Calculate Upside/Downside Ratio", args_schema=SymbolArgs)
def calculate_upside_downside_ratio(symbol: str) -> str:
    """
    Calculates the upside/downside ratio for a given stock symbol.
    This is a measure of the potential profit to potential loss.
    """
    logger.info(f"🔧 TOOL CALLED: calculate_upside_downside_ratio('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y")
        
        if hist.empty:
            return f"No historical data found for {symbol}"
            
        # A simple way to calculate this is to look at the 52-week high and low
        high_52_week = hist['High'].max()
        low_52_week = hist['Low'].min()
        current_price = hist['Close'].iloc[-1]
        
        upside = high_52_week - current_price
        downside = current_price - low_52_week
        
        if downside == 0:
            return f"Cannot calculate upside/downside ratio for {symbol} as downside is zero."
            
        ratio = upside / downside
        
        return f"Upside/Downside Ratio for {symbol}: {ratio:.2f}"
    except Exception as e:
        return f"Error calculating upside/downside ratio for {symbol}: {str(e)}"

@tool("Calculate Stop-Loss/Take-Profit Levels", args_schema=SymbolArgs)
def calculate_stop_loss_take_profit(symbol: str, risk_reward_ratio: float = 2.0) -> str:
    """
    Calculates suggested stop-loss and take-profit levels based on recent volatility.
    """
    logger.info(f"🔧 TOOL CALLED: calculate_stop_loss_take_profit('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="3mo")
        
        if hist.empty:
            return f"No historical data found for {symbol}"
        
        # Use Average True Range (ATR) for volatility
        high_low = hist['High'] - hist['Low']
        high_close = np.abs(hist['High'] - hist['Close'].shift())
        low_close = np.abs(hist['Low'] - hist['Close'].shift())
        
        ranges = np.vstack([high_low, high_close, low_close]).T
        true_range = np.max(ranges, axis=1)
        
        atr = np.mean(true_range[-14:]) # 14-day ATR
        
        current_price = hist['Close'].iloc[-1]
        
        stop_loss = current_price - 2 * atr
        take_profit = current_price + (risk_reward_ratio * 2 * atr)
        
        return f"Stop-Loss: {stop_loss:.2f}, Take-Profit: {take_profit:.2f}"
    except Exception as e:
        return f"Error calculating stop-loss/take-profit for {symbol}: {str(e)}"

@tool("Calculate Sharpe Ratio", args_schema=SymbolArgs)
def calculate_sharpe_ratio(symbol: str, risk_free_rate: float = 0.02) -> str:
    """
    Calculates the Sharpe Ratio for a given stock, a measure of risk-adjusted return.
    """
    logger.info(f"🔧 TOOL CALLED: calculate_sharpe_ratio('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y")
        
        if hist.empty:
            return f"No historical data found for {symbol}"
        
        # Calculate daily returns
        daily_returns = hist['Close'].pct_change().dropna()
        
        # Calculate excess returns
        excess_returns = daily_returns - (risk_free_rate / 252)
        
        # Calculate Sharpe Ratio
        sharpe_ratio = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
        
        return f"Sharpe Ratio for {symbol}: {sharpe_ratio:.2f}"
    except Exception as e:
        return f"Error calculating Sharpe Ratio for {symbol}: {str(e)}"

@tool("Calculate Sortino Ratio", args_schema=SymbolArgs)
def calculate_sortino_ratio(symbol: str, risk_free_rate: float = 0.02) -> str:
    """
    Calculates the Sortino Ratio, a variation of the Sharpe Ratio that only considers downside volatility.
    """
    logger.info(f"🔧 TOOL CALLED: calculate_sortino_ratio('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y")
        
        if hist.empty:
            return f"No historical data found for {symbol}"
        
        # Calculate daily returns
        daily_returns = hist['Close'].pct_change().dropna()
        
        # Calculate target returns
        target_returns = risk_free_rate / 252
        
        # Calculate downside deviation
        downside_returns = daily_returns[daily_returns < target_returns]
        downside_deviation = np.std(downside_returns)
        
        if downside_deviation == 0:
            return f"Cannot calculate Sortino Ratio for {symbol} as there is no downside deviation."
        
        # Calculate Sortino Ratio
        expected_return = daily_returns.mean()
        sortino_ratio = (expected_return - risk_free_rate/252) / downside_deviation * np.sqrt(252)
        
        return f"Sortino Ratio for {symbol}: {sortino_ratio:.2f}"
    except Exception as e:
        return f"Error calculating Sortino Ratio for {symbol}: {str(e)}"
