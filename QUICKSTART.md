# Stock AI CrewAI Service — Quick Start Guide

This is the quick start guide for the **CrewAI multi-agent analysis engine** of the Stock AI homelab system. This service coordinates a sequential pipeline of three specialized AI agents (Researcher, Analyst, and Reporter) to generate detailed stock analysis, and enriches it with a deterministic risk/reward analysis pipeline before persisting results to PostgreSQL.

---

## 1. System Architecture

The service sits between a FastAPI bot/interface, local Ollama LLM execution, and a PostgreSQL database.

```mermaid
graph TD
    Client[FastAPI Bot / Telegram Bot] -->|POST /run symbol| FastAPI[FastAPI Server :8001]
    
    subgraph CrewAI Sequential Pipeline
        FastAPI -->|1. Kickoff symbol| Researcher[Researcher Agent]
        Researcher -->|2. Context| Analyst[Analyst Agent]
        Analyst -->|3. Context| Reporter[Reporter Agent]
        
        Researcher -->|Live Tools| yf[yfinance & NewsAPI]
        Analyst -->|Live Tools| pandas_ta[pandas-ta Indicators]
        Reporter -->|Live Tools| SaveDBTool[Save Analysis Tool]
    end
    
    subgraph Infrastructure Core
        LLM[Ollama VM-101 :11434]
        DB[(PostgreSQL LXC-201 :5432)]
    end
    
    Researcher -.->|ollama/llama3.1:8b| LLM
    Analyst -.->|ollama/llama3.1:8b| LLM
    Reporter -.->|ollama/llama3.1:8b| LLM
    
    SaveDBTool -->|Save analysis_results & signals| DB
    
    FastAPI -->|4. Run Risk/Reward Pipeline| RiskPipeline[Risk/Reward Pipeline]
    RiskPipeline -->|Fetch 1Y History| yf
    RiskPipeline -->|Calculate Deterministic Metrics| pandas_ta
    RiskPipeline -->|Direct Synthesis Call| LLM
    RiskPipeline -->|Save risk_analysis| DB
    RiskPipeline -->|5. Return JSON Result| Client
```

---

## 2. Prerequisites

Ensure you have the following installed and running in your environment:
- **Python**: version `3.13` (if running locally without Docker)
- **Docker & Docker Compose**: (if running containerized)
- **Ollama VM**: Running at accessible internal IP (e.g. `192.168.0.135:11434`) with `llama3.1:8b` pulled.
- **PostgreSQL Database**: Accessible internal instance.
- **NewsAPI Key**: Register a free API key at [NewsAPI.org](https://newsapi.org/) (for stock news headlines).

---

## 3. Configuration Setup

1. Copy the template configuration file [.env.example](.env.example) to `.env`:
   ```bash
   cp .env.example .env
   ```

2. Edit [.env](.env) and populate the values:
   ```ini
   OLLAMA_URL=http://192.168.0.135:11434
   OLLAMA_MODEL=llama3.1:8b
   OLLAMA_MODEL_FAST=phi4-mini
   POSTGRES_URL=postgresql://stockai:your_db_password@192.168.0.xxx:5432/stockai
   REDIS_URL=redis://192.168.0.xxx:6379/0
   NEWS_API_KEY=your_news_api_key_here
   ```

> [!IMPORTANT]
   > The primary model (`OLLAMA_MODEL`) **must** support native tool/function calling via Ollama's OpenAI-compatible endpoint. **`llama3.1:8b`** is the recommended model. Do not use models without function calling support (like standard `mistral:7b`), as they will fail validation and generate placeholder outputs.

---

## 4. Database Setup

Ensure the target PostgreSQL database contains the required schemas. Execute the following SQL commands to initialize the database tables:

```sql
-- 1. Table for ReporterAgent to persist qualitative analysis report text
CREATE TABLE IF NOT EXISTS analysis_results (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL,
    report TEXT NOT NULL,
    sentiment VARCHAR(20) NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 2. Table for ReporterAgent to persist quantitative signals
CREATE TABLE IF NOT EXISTS signals (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL,
    signal VARCHAR(10) NOT NULL,
    confidence NUMERIC(4, 2) NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Table for Watchlist symbols parsed by the service
CREATE TABLE IF NOT EXISTS watchlist (
    symbol VARCHAR(10) PRIMARY KEY
);

-- 4. Table for Risk/Reward Pipeline to persist portfolio risk metrics
-- (Refer to: migrations/001_create_risk_analysis.sql)
CREATE TABLE IF NOT EXISTS risk_analysis (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL,
    analysis TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

---

## 5. How to Run the Service

You can run the application containerized (recommended for production) or locally in development mode.

### Option A: Run via Docker Compose (Production)

1. Build and run the services defined in [docker-compose.yml](docker-compose.yml):
   ```bash
   docker compose up --build -d
   ```
2. This runs the FastAPI service on container port `8000` mapped to host port `8001`, and starts a Dozzle real-time log viewer at `http://localhost:8080` (or host IP).

### Option B: Run locally (Development)

1. Create a virtual environment and install dependencies from [requirements.txt](requirements.txt):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Start the FastAPI development server using `uvicorn`:
   ```bash
   python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

---

## 6. Verification & API Usage

### 1. Service Health Check
Verify connections to both the local Ollama instance and the PostgreSQL database.

* **PowerShell**:
  ```powershell
  Invoke-RestMethod -Uri "http://localhost:8001/health"
  ```
* **Curl / Bash**:
  ```bash
  curl http://localhost:8001/health
  ```
* **Expected Response**:
  ```json
  {
    "status": "ok",
    "postgres": "connected",
    "ollama": "connected"
  }
  ```

### 2. Run Analysis for a Stock Symbol
Trigger the 3-agent analysis and risk assessment for a specific ticker symbol (e.g. `AAPL`).

* **PowerShell**:
  ```powershell
  Invoke-RestMethod -Uri "http://localhost:8001/run" -Method POST -ContentType "application/json" -Body '{"symbol":"AAPL"}'
  ```
* **Curl / Bash**:
  ```bash
  curl -X POST -H "Content-Type: application/json" -d '{"symbol":"AAPL"}' http://localhost:8001/run
  ```
* **Expected Response**:
  ```json
  {
    "status": "success",
    "result": {
      "symbol": "AAPL",
      "report": "Apple Inc. shows strong technical momentum with SMA support...\n\n--- Risk & Reward Analysis ---\n{\"confidence\": 0.85, \"current_price\": 189.5, \"buy_price\": 187.0, \"take_profit\": 199.0, \"stop_loss\": 183.0, \"upside_downside_ratio\": 1.6, \"atr\": 3.0, \"risk_level\": \"medium\", ...}",
      "sentiment": "Bullish",
      "signal": "BUY",
      "confidence": 0.85,
      "risk_metrics": {
        "symbol": "AAPL",
        "current_price": 189.5,
        "upside_downside_ratio": 1.6,
        "ud_interpretation": "favorable",
        "sharpe_ratio": 1.45,
        "sortino_ratio": 1.95,
        "max_drawdown_pct": -12.4,
        "var_95_pct": -2.1,
        "cvar_pct": -3.05,
        "buy_price": 187.0,
        "sell_price": 199.0,
        "stop_loss": 183.0,
        "risk_level": "medium",
        "confidence": 0.85,
        "rationale": "Entry price is established near technical support support around $187. Stop-loss configured below 2x ATR boundary."
      }
    }
  }
  ```

### 3. Run Watchlist Analysis
Analyze all symbols stored in the database `watchlist` table:

* **PowerShell**:
  ```powershell
  Invoke-RestMethod -Uri "http://localhost:8001/run-watchlist" -Method POST
  ```
* **Curl / Bash**:
  ```bash
  curl -X POST http://localhost:8001/run-watchlist
  ```

---

## 7. Troubleshooting & Warnings

> [!WARNING]
   > **LLM Model Compatibility**: The crew relies heavily on tool-calling. If the model output contains strings like `Calling tool...` or `Response from get_` without executing tools, the codebase's placeholder checking system ([app/services/crew/crew.py](app/services/crew/crew.py#L51-L60)) will flag warnings in the logs. Stick to **`llama3.1:8b`** or similar models with strong function calling capabilities.

- **Slow Execution Speeds**: Expect a duration of **30–90 seconds** per symbol. This is standard for local multi-agent model evaluation (Researcher, Analyst, and Reporter running sequentially).
- **Ollama Loading Delay**: If another application unloads `llama3.1:8b` from VRAM, you may notice a ~5 second delay on the first execution as the model cold-starts.
- **Ticker Validation**: The endpoint validates tickers against `yfinance` before kickoff. Standard typos (e.g. `APPL` instead of `AAPL`) are rejected with `HTTP 400`.
- **yfinance Rate Limiting**: Limit large-scale runs to prevent rate-limiting. Avoid running `/run-watchlist` on watchlist sizes greater than 5-10 symbols in quick succession.
- **Dozzle Log Viewer**: Monitor operations, trace tool executions, and audit LLM prompts live by opening `http://<host-ip>:8080`.
