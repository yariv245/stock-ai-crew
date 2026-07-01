import numpy as np
import pandas as pd
import yfinance as yf
import logging

logger = logging.getLogger(__name__)

def fetch_history(symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download 1-year daily history once and derive the 3-month window from it.
    Returns (hist_1y, hist_3m) where hist_3m is the last ~63 trading days.
    """
    ticker = yf.Ticker(symbol)
    hist_1y = ticker.history(period="1y")
    if hist_1y.empty:
        raise ValueError(f"No historical data available for '{symbol}'")
    hist_3m = hist_1y.iloc[-63:]   # ≈ 3 calendar months of trading days
    return hist_1y, hist_3m

def get_risk_free_rate() -> float:
    """Fetch the 10-year US Treasury yield as the risk-free rate (fallback 2%)."""
    try:
        tnx = yf.Ticker("^TNX")
        hist = tnx.history(period="5d")
        if not hist.empty:
            rate = float(hist["Close"].iloc[-1]) / 100
            if 0.0 < rate < 0.15:
                return rate
    except Exception:
        pass
    return 0.02

def calc_upside_downside(hist_1y: pd.DataFrame) -> dict:
    current = float(hist_1y["Close"].iloc[-1])
    high_p90 = float(hist_1y["High"].quantile(0.90))
    low_p10  = float(hist_1y["Low"].quantile(0.10))
    upside   = high_p90 - current
    downside = current  - low_p10

    if downside <= 0:
        ratio          = None
        interpretation = "incalculable"
    else:
        ratio          = round(upside / downside, 2)
        interpretation = "favorable" if ratio > 1.5 else "moderate" if ratio > 1.0 else "unfavorable"

    return {
        "current_price":          round(current, 2),
        "upside_downside_ratio":  ratio,
        "ud_interpretation":      interpretation,
        "high_p90":               round(high_p90, 2),
        "low_p10":                round(low_p10, 2),
    }

def calc_atr_levels(hist_3m: pd.DataFrame, risk_reward_ratio: float = 2.0) -> dict:
    """ATR-based stop-loss and take-profit using EWM(14) smoothing."""
    # Optimization: vectorized calculations
    high_low    = hist_3m["High"] - hist_3m["Low"]
    high_close  = np.abs(hist_3m["High"] - hist_3m["Close"].shift())
    low_close   = np.abs(hist_3m["Low"]  - hist_3m["Close"].shift())
    true_range  = np.max(np.vstack([high_low, high_close, low_close]).T, axis=1)
    atr         = float(pd.Series(true_range).ewm(span=14, adjust=False).mean().iloc[-1])
    current     = float(hist_3m["Close"].iloc[-1])

    raw_stop = current - 2 * atr
    if raw_stop <= 0:
        stop_loss     = round(current * 0.90, 2)
        stop_loss_pct = 10.0
    else:
        stop_loss     = round(raw_stop, 2)
        stop_loss_pct = round((2 * atr / current) * 100, 1)

    take_profit     = round(current + (risk_reward_ratio * 2 * atr), 2)
    take_profit_pct = round((risk_reward_ratio * 2 * atr / current) * 100, 1)

    return {
        "atr_14d_ewm":    round(atr, 2),
        "atr_stop_loss":  stop_loss,
        "atr_stop_pct":   stop_loss_pct,
        "atr_take_profit":  take_profit,
        "atr_take_pct":   take_profit_pct,
    }

def calc_sharpe(daily_returns: pd.Series, rfr: float) -> dict:
    excess = daily_returns - (rfr / 252)
    std = float(np.std(excess))
    sharpe = round(float(np.mean(excess)) / std * np.sqrt(252), 2) if std > 0 else None
    return {
        "sharpe_ratio":      sharpe,
        "risk_free_rate_pct": round(rfr * 100, 2),
    }

def calc_sortino(daily_returns: pd.Series, rfr: float) -> dict:
    target = rfr / 252
    downside_rets = daily_returns[daily_returns < target]
    dd = float(np.std(downside_rets))
    sortino = round((float(daily_returns.mean()) - target) / dd * np.sqrt(252), 2) if dd > 0 else None
    return {"sortino_ratio": sortino}

def calc_max_drawdown(hist_1y: pd.DataFrame) -> dict:
    cummax = hist_1y["Close"].cummax()
    drawdown = (hist_1y["Close"] - cummax) / cummax
    max_dd = round(float(drawdown.min()) * 100, 1)
    worst_date = drawdown.idxmin().strftime("%Y-%m-%d")
    days_in_dd = int((drawdown < 0).sum())
    return {
        "max_drawdown_pct": max_dd,
        "worst_date":       worst_date,
        "days_in_drawdown": days_in_dd,
    }

def calc_var(daily_returns: pd.Series, confidence: float = 0.95) -> dict:
    threshold = daily_returns.quantile(1 - confidence)
    var = round(float(threshold) * 100, 2)
    cvar = round(float(daily_returns[daily_returns <= threshold].mean()) * 100, 2)
    return {
        "var_95_pct":  var,
        "cvar_pct":    cvar,
    }

def calculate_all_metrics(symbol: str) -> dict:
    """
    Phase 1 + 2: One network call, six deterministic calculations.
    Returns a flat dict of all risk metrics.
    """
    logger.info(f"📊 [Pipeline] Fetching 1Y history for {symbol} (single call)")
    hist_1y, hist_3m = fetch_history(symbol)
    rfr = get_risk_free_rate()

    # Optimization: Calculate daily returns once and pass it around
    daily_returns = hist_1y["Close"].pct_change().dropna()

    metrics: dict = {"symbol": symbol}
    metrics.update(calc_upside_downside(hist_1y))
    metrics.update(calc_atr_levels(hist_3m))
    metrics.update(calc_sharpe(daily_returns, rfr))
    metrics.update(calc_sortino(daily_returns, rfr))
    metrics.update(calc_max_drawdown(hist_1y))
    metrics.update(calc_var(daily_returns))

    logger.info(f"✅ [Pipeline] All metrics calculated for {symbol}: {list(metrics.keys())}")
    return metrics
