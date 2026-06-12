# CONTEXT.md — Stock AI CrewAI Agents (stock-ai-crew)

## Project Overview

This is the **CrewAI multi-agent analysis engine** of the Stock AI homelab system. It runs three specialized AI agents sequentially — Researcher, Analyst, and Reporter — to produce deep, structured stock analysis reports. All LLM inference is handled locally via Ollama on VM-101 using `llama3.1:8b`.

The service runs inside **LXC-203** on a self-hosted Proxmox homelab.

---

## Architecture Role

```
FastAPI Bot (LXC-200:8000)  ←── direct call from Telegram /analyze command
        ↓  POST /run {"symbol": "AAPL"}
CrewAI Agents (this service, LXC-203:8001)
        │
        ├── ResearcherAgent  → yfinance + NewsAPI (live tool calls inside the crew)
        ├── AnalystAgent     → pandas-ta indicators (live tool calls inside the crew)
        └── ReporterAgent    → synthesizes → saves to PostgreSQL via tool call
        ↓
  Ollama LLM (VM-101:11434) — llama3.1:8b for all agents
        ↓
  PostgreSQL (LXC-201:5432) — saves analysis_results + signals
```

### Tool-Calling Architecture (Important)
All market data and news is **fetched via live tool calls during crew execution** — each agent is given CrewAI tools and calls them at runtime. This design was chosen because:
- llama3.1:8b supports native function/tool calling via Ollama's OpenAI compatibility layer
- Agents receive actual tool outputs (not pre-fetched context strings)
- Placeholder detection in `crew.py` guards against cases where the LLM fails to call tools and fabricates data instead

---

## Infrastructure

| Resource | Value |
|---|---|
| **Host** | Proxmox LXC-203 |
| **OS** | Debian 13 (Trixie) |
| **Python** | 3.13 |
| **Runtime** | Docker + docker-compose |
| **Internal IP** | `192.168.0.113` |
| **Port** | `8001` (maps to container port `8000`) |
| **Repo** | `https://github.com/yariv245/stock-ai-crew` |
| **Log viewer** | Dozzle at `http://192.168.0.113:8080` |

---

## Environment Variables

All secrets live in `.env` (gitignored). Use `.env.example` as the template.

| Variable | Description | Example |
|---|---|---|
| `OLLAMA_URL` | Ollama API base URL | `http://192.168.0.135:11434` |
| `OLLAMA_MODEL` | Primary model for all agents | `llama3.1:8b` |
| `OLLAMA_MODEL_FAST` | Fast model for lightweight tasks | `phi4-mini` |
| `POSTGRES_URL` | PostgreSQL connection string | `postgresql://stockai:pass@192.168.0.xxx:5432/stockai` |
| `REDIS_URL` | Redis connection string | `redis://192.168.0.xxx:6379/0` |
| `NEWS_API_KEY` | NewsAPI.org key (free tier, 100 req/day) | `abc123...` |

> **Note:** `OPENAI_API_KEY` is **not** required. The `.env.example` does not include it, and the codebase uses `ollama/` provider directly via `crewai.LLM`.

---

## Project Structure

```
stock-ai-crew/
├── app/
│   ├── agents.py            # ResearcherAgent, AnalystAgent, ReporterAgent definitions
│   ├── crew.py              # Assembles crew, runs sequential pipeline, output validation
│   ├── main.py              # FastAPI entry point — exposes /run, /run-watchlist, /health
│   ├── models.py            # Pydantic models (RiskRewardAnalysis)
│   ├── risk_reward_pipeline.py  # Deterministic risk/reward calculations (Phase 1–5)
│   ├── stock_tasks.py       # CrewAI Task definitions with context chaining
│   └── tools/
│       ├── market_tools.py  # yfinance + NewsAPI tool functions (CrewAI @tool decorated)
│       └── db_tools.py      # PostgreSQL save function (asyncpg, CrewAI @tool decorated)
├── migrations/              # DB migration scripts
├── tests/                   # Test suite
├── Dockerfile               # FROM python:3.13-slim, runs app on port 8000
├── docker-compose.yml       # Port 8001→8000, env_file, dozzle on 8080
├── requirements.txt
├── .env                     # Secret — gitignored
├── .env.example             # Committed template
└── CONTEXT.md               # This file
```

---

## Key Dependencies

| Package | Purpose |
|---|---|
| `crewai` | Multi-agent orchestration framework |
| `crewai[tools]` | CrewAI tool decorator support |
| `langchain-ollama` | LangChain LLM wrapper for Ollama |
| `fastapi` | REST API to expose crew as a service |
| `uvicorn` | ASGI server |
| `yfinance` | Stock price, fundamentals, news |
| `pandas` | DataFrame handling |
| `pandas_ta` | Technical indicators (RSI, MACD, SMA, Bollinger) |
| `asyncpg` | Async PostgreSQL driver |
| `redis` | Redis client |
| `pydantic` | Data validation and models |
| `requests` | HTTP client (NewsAPI calls, Ollama health check) |

> **Note:** `httpx`, `pydantic-settings`, and `newsapi-python` are **not** in `requirements.txt`. NewsAPI is called directly with `requests`. Settings are loaded via `os.getenv()`.

---

## The Three Agents

All agents are defined in `app/agents.py`. Each calls `get_llm()` which reads `OLLAMA_URL` and `OLLAMA_MODEL` from environment and returns `LLM(model="ollama/<model>", base_url=<url>)`.

### ResearcherAgent (`create_researcher`)
- **Role**: Senior Stock Market Researcher
- **Tools**: `get_current_price_and_volume`, `get_recent_news`, `get_basic_fundamentals`
- **Behavior**: Calls all three tools to gather live data; `allow_delegation=False`, `max_iter=10`
- **Output**: Consumed by AnalystAgent and ReporterAgent as task context
- **LLM**: `ollama/llama3.1:8b`

**Data it collects (via tools):**
- Current price + volume
- Last 5 news headlines (last 7 days) from NewsAPI
- P/E ratio, Market Cap, Earnings date

### AnalystAgent (`create_analyst`)
- **Role**: Technical and Fundamental Analyst
- **Tools**: `get_technical_indicators`
- **Behavior**: Calls the Calculate Technical Indicators tool to compute real indicator values
- **Indicators**: RSI (14), MACD (12/26/9), Bollinger Bands (20/2), SMA 50, SMA 200, support/resistance (20-day high/low)
- **Output**: Consumed by ReporterAgent as task context
- **LLM**: `ollama/llama3.1:8b`

### ReporterAgent (`create_reporter`)
- **Role**: Investment Strategist and Reporter
- **Tools**: `save_analysis_results`
- **Behavior**: Synthesizes researcher + analyst context into a structured report, then **must** call `save_analysis_results` tool to persist to PostgreSQL
- **Output**: Structured Pydantic `ReportOutput` (`symbol`, `report`, `sentiment`, `signal`, `confidence`)
- **LLM**: `ollama/llama3.1:8b`

---

## LLM Configuration (agents.py)

```python
from crewai import LLM

def get_llm(model_env_var="OLLAMA_MODEL", agent_role="Unknown"):
    ollama_url = os.getenv("OLLAMA_URL", "http://192.168.0.135:11434")
    model_name = os.getenv(model_env_var, "llama3.1:8b")
    return LLM(model=f"ollama/{model_name}", base_url=ollama_url)
```

> ⚠️ The provider is `ollama/` (not `ollama_chat/`). CrewAI manages the chat format internally.

---

## API Endpoints

| Method | Path | Body | Description |
|---|---|---|---|
| `GET` | `/health` | — | Checks Ollama + PostgreSQL connectivity |
| `POST` | `/run` | `{"symbol": "AAPL"}` | Validates ticker, runs full 3-agent pipeline, then risk/reward pipeline |
| `POST` | `/run-watchlist` | — | Fetches watchlist from PostgreSQL `watchlist` table, runs crew for each symbol |

### Example Response from `/run`
```json
{
  "status": "success",
  "result": {
    "symbol": "AAPL",
    "report": "Apple Inc. shows strong momentum with RSI at 58...",
    "sentiment": "Bullish",
    "signal": "BUY",
    "confidence": 0.82,
    "upside_downside_ratio": 1.5,
    "stop_loss": 180.0,
    "take_profit": 210.0,
    "sharpe_ratio": 1.2,
    "sortino_ratio": 1.8,
    "analysis_summary": "..."
  }
}
```

> **Note:** The `/run` response is wrapped in `{"status": "success", "result": {...}}`. The result is further enriched by `risk_reward_pipeline.py` after the crew completes.

---

## Sequential Pipeline Flow

```
POST /run {"symbol": "AAPL"}
        │
        ▼ validate_ticker() — rejects invalid symbols (HTTP 400)
        │
        ▼
crew.kickoff(inputs={'symbol': 'AAPL'})
        │
        ▼
[Task 1] research_task → ResearcherAgent
        │  tools: get_current_price_and_volume, get_recent_news, get_basic_fundamentals
        ▼
[Task 2] analysis_task → AnalystAgent
        │  tools: get_technical_indicators
        │  context: [research_task]
        ▼
[Task 3] report_task → ReporterAgent
           tools: save_analysis_results
           context: [research_task, analysis_task]
           output_pydantic: ReportOutput
           → saves to PostgreSQL
           → returns structured dict
        │
        ▼
run_risk_reward_pipeline(symbol, signal, result)
        │
        ▼ enriched result returned to caller
```

---

## Output Validation (crew.py)

`crew.py` contains several post-processing guards applied to the raw crew output:

- **Placeholder detection** (`_has_placeholder_data`): Scans output for patterns like `[Headline`, `$XYZ`, `X.XX`, `Calling tool...` etc. — warns if the LLM narrated tool calls instead of executing them.
- **Symbol mismatch correction**: If `result.symbol != requested symbol` (e.g., LLY → LYFT mixup), it is corrected.
- **Signal normalization** (`_normalize_signal`): Maps aliases (`long→BUY`, `short→SELL`, `neutral→HOLD`, etc.) to valid values.
- **Sentiment normalization** (`_normalize_sentiment`): Maps `positive→Bullish`, `negative→Bearish`, etc.
- **Report validation** (`_validate_report`): Rejects empty strings, dashes, or `N/A` reports.

---

## Database Tables Used (PostgreSQL — LXC-201)

```sql
-- Written by save_analysis_results tool (called by ReporterAgent)
INSERT INTO analysis_results (symbol, report, sentiment, created_at)
VALUES ('AAPL', '...report text...', 'Bullish', NOW());

INSERT INTO signals (symbol, signal, confidence, created_at)
VALUES ('AAPL', 'BUY', 0.82, NOW());

-- Watchlist symbols are read from:
SELECT symbol FROM watchlist;
```

> **Note:** The `agent_logs` table is **not** currently written to by this service. The `analysis_results` table stores `symbol`, `report`, `sentiment`, `created_at` — not `agent`, `model`, or `prompt` columns.

---

## Models on VM-101 (Ollama)

| Model | Pull Command | Used For |
|---|---|---|
| `llama3.1:8b` | `ollama pull llama3.1:8b` | All 3 CrewAI agents (primary) |
| `phi4-mini` | `ollama pull phi4-mini` | Fast signals in FastAPI (not used here) |
| `mistral:7b-instruct-q4_K_M` | already pulled | Pure text — not used for tool calling |

> **Why llama3.1:8b?** Mistral 7B does not support function/tool calling via Ollama's OpenAI compatibility layer. llama3.1:8b is Meta (USA), fits in 6GB VRAM, and has native tool calling support. Qwen2.5 was considered but rejected due to being a Chinese model.

---

## Deployment

### First Time
```bash
git clone https://github.com/yariv245/stock-ai-crew
cd stock-ai-crew
cp .env.example .env
nano .env          # fill in all values
docker compose up -d
```

### Update Deployment
```bash
git pull && docker compose up --build -d
```

### View Logs
```bash
docker compose logs -f
# or via Dozzle at http://192.168.0.113:8080
```

### Health Check from Windows PowerShell
```powershell
Invoke-RestMethod -Uri "http://192.168.0.113:8001/health"
# Expected: status=ok, postgres=connected, ollama=connected
```

### Test Full Pipeline
```powershell
Invoke-RestMethod -Uri "http://192.168.0.113:8001/run" -Method POST -ContentType "application/json" -Body '{"symbol":"AAPL"}'
```

---

## Known Issues & Notes

- **LLY returned placeholder text** (`[overall trend based on...]`) — the ReporterAgent didn't fill in the template. This is a prompt engineering issue. The reporter task prompt needs stricter instructions to never return template placeholders. `crew.py` now has `_has_placeholder_data()` detection and `_validate_report()` to catch these.
- **APPL typo** — always use correct ticker symbols. `validate_ticker()` in `main.py` now rejects invalid symbols with HTTP 400 before running the crew.
- **Analysis takes 30–90 seconds** per symbol — normal for local 8B model inference. Inform the Telegram user with a "⏳ Analyzing..." message before calling this service.
- **One model loaded at a time** — Ollama unloads/loads models between requests. If phi4-mini was recently used by FastAPI, the first CrewAI call will have a cold start delay (~5s) while llama3.1:8b loads into VRAM.
- **yfinance rate limiting** — avoid `/run-watchlist` with more than 5 symbols in quick succession.
- **nomic-embed-text** — if CrewAI memory/knowledge sources are enabled, pull `ollama pull nomic-embed-text` on VM-101 and configure `embedder` in `crew.py` to use Ollama embeddings. Currently `memory=False` in the crew to avoid Redis connection errors.
- **crew.kickoff runs in thread pool** — `main.py` uses `loop.run_in_executor(None, run_stock_analysis_crew, symbol)` to avoid blocking the asyncio event loop.

---

## Related Services

| Service | Repo | Internal URL | Purpose |
|---|---|---|---|
| FastAPI + Telegram Bot | `stock-ai-agent` | `http://192.168.0.xxx:8000` | User interface, quick signals, watchlist |
| Ollama LLM | VM-101 | `http://192.168.0.135:11434` | LLM inference engine |
| PostgreSQL + Redis | LXC-201 | `192.168.0.xxx:5432 / 6379` | Persistence + caching |

---

## Last Updated
June 2026 — switched from mistral:7b to llama3.1:8b for tool calling support. Live tool-calling architecture adopted (agents call tools at runtime). Output validation and normalization added to `crew.py`. Risk/reward pipeline integrated post-crew.
