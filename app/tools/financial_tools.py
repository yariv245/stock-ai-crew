import yfinance as yf
import numpy as np
import pandas as pd
import logging
from pydantic import BaseModel, Field
from crewai.tools import tool

logger = logging.getLogger(__name__)

class SymbolArgs(BaseModel):
    symbol: str = Field(..., description="The stock ticker symbol (e.g., 'TSLA').")

def _get_risk_free_rate() -> float:
    """Fetch the current 10-year US Treasury yield as the risk-free rate."""
    try:
        tnx = yf.Ticker("^TNX")
        hist = tnx.history(period="5d")
        if not hist.empty:
            rate = float(hist['Close'].iloc[-1]) / 100
            if 0.0 < rate < 0.15:
                return rate
    except Exception:
        pass
    return 0.02

@tool("Calculate Upside/Downside Ratio")
def calculate_upside_downside_ratio(symbol: str) -> str:
    """
    Calculates the upside/downside ratio for a given stock symbol.
    Uses 90th/10th percentiles of the 52-week range to avoid outlier distortion.
    """
    logger.info(f"🔧 TOOL CALLED: calculate_upside_downside_ratio('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y")

        if hist.empty:
            return f"No historical data found for {symbol}"

        high_percentile = hist['High'].quantile(0.90)
        low_percentile = hist['Low'].quantile(0.10)
        current_price = hist['Close'].iloc[-1]

        upside = high_percentile - current_price
        downside = current_price - low_percentile

        if downside <= 0:
            return f"Cannot calculate upside/downside ratio for {symbol} as downside is zero."

        ratio = upside / downside
        interpretation = "favorable" if ratio > 1.5 else "moderate" if ratio > 1.0 else "unfavorable"

        return (f"Upside/Downside Ratio for {symbol}: {ratio:.2f} ({interpretation}) | "
                f"90th percentile high: {high_percentile:.2f}, "
                f"10th percentile low: {low_percentile:.2f}, "
                f"Current: {current_price:.2f}")
    except Exception as e:
        return f"Error calculating upside/downside ratio for {symbol}: {str(e)}"

@tool("Calculate Stop-Loss/Take-Profit Levels")
def calculate_stop_loss_take_profit(symbol: str, risk_reward_ratio: float = 2.0) -> str:
    """
    Calculates suggested stop-loss and take-profit levels based on recent volatility.
    Uses exponential moving average of ATR for smoother volatility estimates.
    """
    logger.info(f"🔧 TOOL CALLED: calculate_stop_loss_take_profit('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="3mo")

        if hist.empty:
            return f"No historical data found for {symbol}"

        high_low = hist['High'] - hist['Low']
        high_close = np.abs(hist['High'] - hist['Close'].shift())
        low_close = np.abs(hist['Low'] - hist['Close'].shift())

        ranges = np.vstack([high_low, high_close, low_close]).T
        true_range = np.max(ranges, axis=1)

        atr_series = pd.Series(true_range)
        atr = atr_series.ewm(span=14).mean().iloc[-1]

        current_price = hist['Close'].iloc[-1]

        stop_loss = current_price - 2 * atr
        if stop_loss <= 0:
            logger.warning(f"Calculated stop-loss <= 0 ({stop_loss:.2f}) for {symbol} due to high ATR ({atr:.2f}). Capping stop-loss at 10% below current price.")
            stop_loss = current_price * 0.90
            stop_loss_pct = 10.0
        else:
            stop_loss_pct = (2 * atr / current_price) * 100

        take_profit = current_price + (risk_reward_ratio * 2 * atr)
        take_profit_pct = (risk_reward_ratio * 2 * atr / current_price) * 100

        return (f"Stop-Loss: {stop_loss:.2f} ({stop_loss_pct:.1f}% below current), "
                f"Take-Profit: {take_profit:.2f} ({take_profit_pct:.1f}% above current), "
                f"ATR (14d EWM): {atr:.2f}")
    except Exception as e:
        return f"Error calculating stop-loss/take-profit for {symbol}: {str(e)}"

@tool("Calculate Sharpe Ratio")
def calculate_sharpe_ratio(symbol: str) -> str:
    """
    Calculates the Sharpe Ratio for a given stock, a measure of risk-adjusted return.
    Uses the current 10-year Treasury yield as the risk-free rate.
    """
    logger.info(f"🔧 TOOL CALLED: calculate_sharpe_ratio('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y")

        if hist.empty:
            return f"No historical data found for {symbol}"

        daily_returns = hist['Close'].pct_change().dropna()
        risk_free_rate = _get_risk_free_rate()
        excess_returns = daily_returns - (risk_free_rate / 252)

        std_dev = np.std(excess_returns)
        if std_dev == 0:
            return f"Cannot calculate Sharpe Ratio for {symbol} as standard deviation of excess returns is zero."

        sharpe_ratio = np.mean(excess_returns) / std_dev * np.sqrt(252)

        return f"Sharpe Ratio (1Y) for {symbol}: {sharpe_ratio:.2f} (risk-free rate: {risk_free_rate*100:.2f}%)"
    except Exception as e:
        return f"Error calculating Sharpe Ratio for {symbol}: {str(e)}"

@tool("Calculate Sortino Ratio")
def calculate_sortino_ratio(symbol: str) -> str:
    """
    Calculates the Sortino Ratio, a variation of the Sharpe Ratio that only considers downside volatility.
    Uses the current 10-year Treasury yield as the risk-free rate.
    """
    logger.info(f"🔧 TOOL CALLED: calculate_sortino_ratio('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y")

        if hist.empty:
            return f"No historical data found for {symbol}"

        daily_returns = hist['Close'].pct_change().dropna()
        risk_free_rate = _get_risk_free_rate()
        target_returns = risk_free_rate / 252

        downside_returns = daily_returns[daily_returns < target_returns]
        downside_deviation = np.std(downside_returns)

        if downside_deviation == 0:
            return f"Cannot calculate Sortino Ratio for {symbol} as there is no downside deviation."

        expected_return = daily_returns.mean()
        sortino_ratio = (expected_return - risk_free_rate/252) / downside_deviation * np.sqrt(252)

        return f"Sortino Ratio (1Y) for {symbol}: {sortino_ratio:.2f} (risk-free rate: {risk_free_rate*100:.2f}%)"
    except Exception as e:
        return f"Error calculating Sortino Ratio for {symbol}: {str(e)}"

@tool("Calculate Maximum Drawdown")
def calculate_max_drawdown(symbol: str) -> str:
    """
    Calculates the maximum drawdown over the past year — the largest peak-to-trough decline.
    """
    logger.info(f"🔧 TOOL CALLED: calculate_max_drawdown('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y")

        if hist.empty:
            return f"No historical data found for {symbol}"

        cumulative_max = hist['Close'].cummax()
        drawdown = (hist['Close'] - cumulative_max) / cumulative_max
        max_drawdown = drawdown.min() * 100
        worst_date = drawdown.idxmin().strftime('%Y-%m-%d')
        days_in_drawdown = (drawdown < 0).sum()

        return (f"Max Drawdown (1Y) for {symbol}: {max_drawdown:.1f}% "
                f"(occurred on {worst_date}) | "
                f"Days in drawdown: {days_in_drawdown}")
    except Exception as e:
        return f"Error calculating max drawdown for {symbol}: {str(e)}"

@tool("Calculate Value at Risk")
def calculate_value_at_risk(symbol: str, confidence: float = 0.95) -> str:
    """
    Calculates the Value at Risk (VaR) for a given stock — the worst expected daily loss
    at the specified confidence level. Also reports Conditional VaR (Expected Shortfall).
    """
    logger.info(f"🔧 TOOL CALLED: calculate_value_at_risk('{symbol}')")
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y")

        if hist.empty:
            return f"No historical data found for {symbol}"

        daily_returns = hist['Close'].pct_change().dropna()
        var = daily_returns.quantile(1 - confidence) * 100
        threshold = daily_returns.quantile(1 - confidence)
        conditional_var = daily_returns[daily_returns <= threshold].mean() * 100

        return (f"VaR ({confidence*100:.0f}%, 1Y) for {symbol}: {var:.2f}% | "
                f"Expected Shortfall (CVaR): {conditional_var:.2f}%")
    except Exception as e:
        return f"Error calculating Value at Risk for {symbol}: {str(e)}"
