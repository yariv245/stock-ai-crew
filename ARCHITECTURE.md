# Stock AI Crew - Project Documentation

This document provides a comprehensive overview of the `stock-ai-crew` architecture, technology stack, agent roles, and data flows.

## 1. Technology Stack

The project is built on a modern, asynchronous Python stack leveraging local AI models:

*   **API Framework**: [FastAPI](https://fastapi.tiangolo.com/) - Provides a high-performance REST API for triggering analysis tasks (`/run` and `/run-watchlist`).
*   **Multi-Agent Orchestration**: [CrewAI](https://www.crewai.com/) - Orchestrates the sequential pipeline of distinct AI agents (Researcher, Analyst, Reporter).
*   **Local LLM Integration**: [Ollama](https://ollama.ai/) - Used to run open-source models (defaulting to `llama3.1:8b`) locally, ensuring data privacy and reducing API costs.
*   **Financial Data Retrieval**: `yfinance` - Fetches real-time and historical stock data (price, volume, news, and fundamentals).
*   **Database**: PostgreSQL via `asyncpg` - High-performance asynchronous database driver to persist stock analysis results and risk profiles.
*   **Data Science & Technical Analysis**: `pandas`, `pandas_ta`, and `numpy` - Used for heavy deterministic calculations of risk metrics (Sharpe, Sortino, VaR) and technical indicators.
*   **Containerization**: Docker & Docker Compose - Used to containerize the FastAPI service and provide log viewing via Dozzle.

---

## 2. Agent Roles

The core analysis is performed by a CrewAI process comprising three specialized agents operating sequentially:

### 1. Senior Stock Market Researcher
*   **Goal**: Gather comprehensive, real market data for a given symbol.
*   **Tools**:
    *   `Get Current Price and Volume`
    *   `Get Recent News Headlines`
    *   `Get Basic Fundamentals` (P/E ratio, market cap, earnings dates)
*   **Behavior**: It strictly uses tools to pull live data without fabricating numbers or narrating its actions.

### 2. Technical and Fundamental Analyst
*   **Goal**: Calculate technical indicators and analyze trend direction.
*   **Tools**:
    *   `Calculate Technical Indicators` (calculates RSI, MACD, Bollinger Bands, and SMAs)
*   **Behavior**: Analyzes the researcher's output and determines support/resistance levels. It strictly interprets real tool outputs (e.g., RSI < 30 is oversold).

### 3. Investment Strategist and Reporter
*   **Goal**: Synthesize research and analysis into a final investment report.
*   **Tools**:
    *   `Save Analysis Results`
*   **Behavior**: Produces a definitive trading signal (`BUY`, `SELL`, or `HOLD`) and sentiment (`Bullish`, `Bearish`, or `Neutral`). It persists the final result to the PostgreSQL database.

---

## 3. Execution Flows

### Primary Pipeline Flow (`/run` endpoint)

1.  **Request Reception**: FastAPI receives a `POST` request with a stock ticker symbol.
2.  **Validation**: The symbol is validated against `yfinance` to ensure historical data exists.
3.  **CrewAI Execution (`crew.py`)**:
    *   The 3 agents run sequentially (Researcher -> Analyst -> Reporter).
    *   The pipeline generates a final report, trading signal, sentiment, and confidence score.
    *   The LLM output is heavily validated (e.g., normalizing aliases like "long" to "BUY", checking for placeholder hallucinations).
4.  **Risk/Reward Pipeline Execution (`risk_reward_pipeline.py`)**:
    *   If the resulting signal is `BUY` or `HOLD`, an advanced, deterministic risk calculation pipeline is triggered.
5.  **Response**: The combined analysis and risk metrics are returned as a JSON response.

### Risk/Reward Pipeline Deep Dive

The Risk/Reward Pipeline is designed as a highly deterministic "Pre-Calculate & Prompt" mechanism. It deliberately bypasses agentic LLM interactions for strict financial math to prevent hallucinations, while still leveraging the LLM for final trade execution reasoning.

*   **Phase 1 - Single Data Fetch**: 
    To minimize latency and network overhead, the pipeline fetches exactly one year (`1y`) of daily historical data via `yfinance`. It then slices the last 63 trading days (approx. 3 months) to use for short-term volatility measures.

*   **Phase 2 - Deterministic Metrics Calculations**: 
    Using `pandas` and `numpy`, the pipeline calculates strict math-based risk metrics without any AI involvement:
    *   **Risk-Free Rate**: Automatically fetched from the 10-year US Treasury Yield (`^TNX`), falling back to 2% if unavailable.
    *   **Upside/Downside Ratio**: Compares the 90th percentile high against the 10th percentile low over the past year.
    *   **ATR (Average True Range)**: A 14-day Exponentially Weighted Moving Average (EWM) calculates daily volatility.
    *   **Dynamic Stop-Loss & Take-Profit**: Uses the ATR to set baseline levels (e.g., Stop Loss = `Current - 2 * ATR`, Take Profit = `Current + RiskRewardRatio * 2 * ATR`).
    *   **Sharpe & Sortino Ratios**: Evaluates standard and downside-risk-adjusted returns against the risk-free rate.
    *   **Maximum Drawdown**: Finds the largest drop from a peak over the 1-year period and counts the days spent in drawdown.
    *   **VaR (Value at Risk) & CVaR (Conditional VaR)**: Calculates the 95% confidence threshold for daily loss and the expected shortfall beyond that threshold.

*   **Phase 3 - Prompt Construction**: 
    The pipeline constructs a large context window prompt for the LLM to act as a "Senior Portfolio Manager." It injects:
    *   The complete (but safely truncated to ~3000 chars) textual report generated by the CrewAI agents.
    *   The entire block of pre-calculated deterministic risk data.
    *   Strict JSON schema instructions requiring the exact `buy_price`, `sell_price`, `stop_loss`, `risk_level`, `confidence`, and `rationale`.

*   **Phase 4 - Direct LLM Call (Validation)**: 
    A direct, non-agentic `POST` request is made to the local Ollama API. 
    *   **Determinism**: It uses a very low temperature (`0.1`) to ensure consistent reasoning.
    *   **JSON Mode**: Enforces `format="json"` at the API level.
    *   **Post-hoc Validation**: The python code intercepts the response and validates basic trade logic: `stop_loss < buy_price < sell_price`. If the LLM violates this constraint, the output is safely discarded.

*   **Phase 5 - Persistence & Formatting**: 
    Asynchronously saves the complete JSON risk profile to the PostgreSQL `risk_analysis` table. Finally, it serializes a clean "Risk & Reward Analysis" block and appends it to the final text report returned to the user.

### Watchlist Flow (`/run-watchlist` endpoint)
1.  **Database Query**: Connects to Postgres to retrieve all symbols in the `watchlist` table.
2.  **Batch Processing**: Iterates through each symbol, validating it and passing it through the standard Primary Pipeline Flow.
3.  **Aggregation**: Returns an aggregated JSON array of results or errors for the entire watchlist.
