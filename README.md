# CrewAI Agent - Project Documentation

This document provides a comprehensive overview of the `crewai_agent` architecture, technology stack, agent roles, and data flows.

## 1. Technology Stack

The project is built on a modern, asynchronous Python stack leveraging local AI models:

*   **Multi-Agent Orchestration**: [CrewAI](https://www.crewai.com/) - Orchestrates the sequential pipeline of distinct AI agents (Researcher, Analyst, Reporter).
*   **Local LLM Integration**: [Ollama](https://ollama.ai/) - Used to run open-source models (defaulting to `llama3.1:8b`) locally, ensuring data privacy and reducing API costs.
*   **Financial Data Retrieval**: `yfinance` - Fetches real-time and historical stock data (price, volume, news, and fundamentals).
*   **Database**: PostgreSQL via `asyncpg` - High-performance asynchronous database driver to persist stock analysis results and risk profiles.
*   **Data Science & Technical Analysis**: `pandas`, `pandas_ta`, and `numpy` - Used for heavy deterministic calculations of risk metrics (Sharpe, Sortino, VaR) and technical indicators.
*   **Containerization**: Docker & Docker Compose - Used to containerize the agent execution and provide log viewing via Dozzle.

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

### Primary Pipeline Flow

1.  **Trigger**: The analysis is triggered for a given stock ticker symbol.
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

## 4. Key Classes and Modules

To enforce strict typing and deterministic outputs, the project utilizes several key Pydantic models and custom tools:

### Pydantic Models (`models.py`, `stock_tasks.py`, `tools/db_tools.py`)
*   **`ReportOutput`**: Enforces the structure of the `Reporter` agent's final output, ensuring `signal`, `sentiment`, `confidence`, and the `report` text are returned correctly.
*   **`RiskRewardAnalysis`**: Represents the structured risk metrics (Sharpe, Sortino, Stop-Loss, Take-Profit, Upside/Downside ratio) calculated during the deterministic risk phase.
*   **`SaveAnalysisArgs`**: Defines the required arguments for the database persistence tool.

### Custom Tools (`tools/market_tools.py` & `tools/db_tools.py`)
*   **`get_current_price_and_volume`**: Leverages `yfinance` to fetch live intraday pricing and volume metrics.
*   **`get_recent_news`**: Integrates with `NewsAPI` to fetch the 5 most recent headlines from the last 7 days.
*   **`get_basic_fundamentals`**: Extracts the Trailing P/E ratio, Market Cap, and upcoming Earnings Dates.
*   **`get_technical_indicators`**: Uses `pandas_ta` to compute RSI(14), MACD, Bollinger Bands, SMAs (50, 200), and short-term support/resistance boundaries.
*   **`save_analysis_results`**: An asynchronous tool (running securely within a thread worker) that inserts the final results directly into the PostgreSQL `analysis_results` and `signals` tables via `asyncpg`.
