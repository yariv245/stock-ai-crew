# Project Handoff — stock-ai-crew

> For an AI reviewing this codebase for architectural brainstorming. This document summarizes
> what the system does, how it's built, where the logic lives, how data flows, and where the
> pain points are for future work.

---

## Project Overview

`stock-ai-crew` is a **multi-agent stock analysis engine** built on CrewAI. For a given ticker
symbol it runs three LLM agents sequentially (**Researcher → Analyst → Reporter**) to produce a
structured investment report (report text, sentiment, signal, confidence), then enriches it with a
**deterministic risk/reward analysis** (Sharpe, Sortino, ATR-based stop-loss/take-profit, VaR, CVaR,
max drawdown) before persisting results to PostgreSQL.

The whole thing is exposed as a small FastAPI service and consumed by an external Telegram/FastAPI
bot (a separate repo/service). All LLM inference is **local** via Ollama (`llama3.1:8b`), so no
proprietary API keys are involved. It runs in Docker on a self-hosted Proxmox homelab.

Notable design principle: **the agentic pipeline handles qualitative analysis, and strict financial
math is deliberately kept OUT of the agents** (to prevent LLM hallucination of numbers). The math is
computed deterministically in code and only handed to the LLM as reference data for a final, low-
temperature trade-price decision.

---

## Tech Stack & Infrastructure

**Languages / Frameworks**
- **Python 3.13** (Docker base image `python:3.13-slim`).
- **FastAPI + Uvicorn** — REST API (`main.py`, routers under `app/api/`).
- **CrewAI** (`crewai`, `crewai[tools]`) — agent orchestration; **langchain-ollama** for the Ollama LLM binding.
- **Pydantic** — request/response schemas.

**Data / Libraries**
- **yfinance** — live price/volume/news/fundamentals and 1Y history.
- **pandas / numpy** — data handling.
- **pandas_ta** — technical indicators (RSI, MACD, Bollinger Bands, SMA).
- **asyncpg** — async PostgreSQL driver (connection pool + per-call connections).
- **redis** — installed/declared but **not currently used** (CrewAI `memory=False` avoids it).
- **requests** — direct NewsAPI + raw Ollama `/api/generate` calls.

**Storage**
- **PostgreSQL** — relational persistence only. There is **no vector database** in the project
  (CrewAI memory/embeddings are disabled; `crew.py` sets `memory=False`).

**Deployment / Infra**
- **Docker + docker-compose**: `docker-compose.yml` runs the app (container port `8000` → host `8001`)
  plus a **Dozzle** log viewer (host `8080`). `.env` file is passed via `env_file:`.
- **CI/CD**: `.github/workflows/deploy.yml` — a **self-hosted** GitHub Actions runner on the Proxmox
  host. On push to `master`, it writes a `.env` from GitHub Secrets and runs `docker compose up -d --build`.
  This is a deploy pipeline, **not** a test/lint gate.
- Single Ollama VM (`192.168.0.135:11434`) and PostgreSQL instance are external dependencies.

---

## Architecture & File Structure

The Python module root is **`app/`** (not the repo root). Every source file uses non-relative imports
(`from core.config`, `from models.schemas`, `from services.crew.crew`), which only resolve when the
working directory is `app/`. The Dockerfile does `WORKDIR /app` + `COPY ./app /app` + `uvicorn main:app`.

```
app/
├── main.py                          # FastAPI entry point; lifespan connects DB pool; includes router
├── core/
│   ├── config.py                    # os.getenv-based settings, logging setup, yfinance tz cache
│   └── database.py                  # asyncpg pool + get_db_connection() FastAPI dependency
├── models/
│   └── schemas.py                   # Pydantic request/response models (RunRequest, RiskRewardAnalysis)
├── api/routers/
│   └── analysis.py                  # POST /run, POST /run-watchlist, GET /health
└── services/
    ├── crew/                        # ALL agentic behavior
    │   ├── agents.py                # Researcher/Analyst/Reporter Agent defs + get_llm()
    │   ├── tasks.py                 # Task defs + ReportOutput pydantic model (chained context)
    │   ├── crew.py                  # Assembles Crew, kickoff, post-output validation/normalization
    │   └── tools/
    │       ├── market_tools.py      # yfinance + NewsAPI @tool decorators (crew-triggered live calls)
    │       └── db_tools.py          # save_analysis_results @tool (writes analysis_results + signals)
    └── risk_reward/                 # deterministic, NON-agentic financial pipeline
        ├── metrics.py               # fetch_history + Sharpe/Sortino/ATR/VaR/CVaR/max-drawdown math
        ├── llm.py                   # build_prompt + direct Ollama /api/generate (JSON, temp 0.1)
        ├── db.py                    # save risk profile JSON to risk_analysis
        └── pipeline.py              # coordinator: metrics → prompt → LLM → persist → append to report
```

**Separation of concerns**
- **`app/services/crew/`** owns everything agentic; **`app/services/risk_reward/`** owns deterministic
  quantitative logic. The two are bridged only by `pipeline.py` (called from the router after the crew).
- **`app/core/`** = config/database plumbing; **`app/api/`** = HTTP layer (thin); **`app/models/`** = schemas.
- `main.py` is intentionally minimal — no business logic.

The **authoritative** structure reference is `.agents/skills/project_structure/SKILL.md`. Note:
`CONTEXT.md` documents an **obsolete flat layout** (`app/agents.py`, `app/stock_tasks.py`) and should be
treated as history, not the current structure.

---

## Database Schema / Data Models

Four tables (no FK relationships — they are independent, keyed by `symbol` + `created_at`):

| Table | Columns | Written by |
|---|---|---|
| `analysis_results` | `id`, `symbol`, `report` (TEXT), `sentiment`, `created_at` | Reporter's `save_analysis_results` tool |
| `signals` | `id`, `symbol`, `signal`, `confidence`, `created_at` | Reporter's `save_analysis_results` tool |
| `watchlist` | `symbol` (PK) | External (seeded); read by `/run-watchlist` |
| `risk_analysis` | `id`, `symbol`, `analysis` (TEXT — JSON blob), `created_at` | risk/reward pipeline `db.save_to_db` |

- `risk_analysis` DDL is in `migrations/001_create_risk_analysis.sql`; the full set is in `QUICKSTART.md §4`.
- **`agent_logs` table is NOT used** by this service (per CONTEXT.md notes).

**Pydantic models**
- `RunRequest` (`symbol`), `RiskRewardAnalysis` (`symbol`, `upside_downside_ratio`, `stop_loss`,
  `take_profit`, `sharpe_ratio`, `sortino_ratio`, `analysis_summary`).
- `ReportOutput` (in `tasks.py`) — the Reporter's structured JSON contract (`symbol`, `report`,
  `sentiment` ∈ {Bullish, Bearish, Neutral}, `signal` ∈ {BUY, SELL, HOLD}, `confidence` ∈ [0,1]).

---

## Core Workflows

### 1. Single-symbol analysis: `POST /run {"symbol": "AAPL"}`
1. `analysis.py` validates the ticker against yfinance (rejects invalid symbols with HTTP 400).
2. The blocking crew call is dispatched via `loop.run_in_executor(...)` so the asyncio loop stays free
   (`run_stock_analysis_crew` in `crew.py`). This is the pattern to keep for any new blocking call.
3. `crew.kickoff` runs sequentially: **Task 1** Researcher (price/volume, news, fundamentals) → **Task 2**
   Analyst (technical indicators via pandas_ta) → **Task 3** Reporter (synthesizes, calls
   `save_analysis_results` tool to persist, returns structured `ReportOutput`).
4. `crew.py` **post-validates** the LLM output before returning: placeholder/fabrication detection,
   symbol-mismatch correction (e.g. LLY→LYFT), signal/sentiment alias normalization (`long→BUY`,
   `positive→Bullish`), and empty-report rejection.
5. Back in the router, if the signal is **BUY or HOLD**, `run_risk_reward_pipeline` runs:
   - `metrics.py` does one yfinance call (1Y history) and computes all deterministic metrics.
   - `llm.py` builds one big prompt (crew report + all metrics) and POSTs to Ollama `/api/generate`
     with `format=json`, `temperature=0.1`; validates `stop_loss < buy_price < sell_price` and discards
     the output if violated.
   - Result is persisted to `risk_analysis` and a formatted "Risk & Reward Analysis" block is appended
     to the report text.
6. Response is wrapped `{"status":"success","result":{...}}` (result now includes `risk_metrics`).

### 2. Watchlist sweep: `POST /run-watchlist`
Reads all `symbol` rows from the `watchlist` table and runs the same per-symbol pipeline sequentially,
collecting per-symbol success/error entries into `{"status":"completed","results":[...]}`. Slow — each
symbol takes 30–90s.

### 3. Health check: `GET /health`
Checks PostgreSQL connectivity (direct connect) and Ollama (HTTP status), returning a
`{"status","postgres","ollama"}` map.

### Persistence paths (two distinct connections)
- Reporter tool `save_analysis_results` opens its **own** asyncpg connection inline
  (`db_tools.py:58`) and inserts into `analysis_results` + `signals`.
- Risk pipeline uses the **FastAPI-injected** `db_conn` (a pooled `asyncpg.Connection` from
  `get_db_connection`) inside `run_risk_reward_pipeline` and writes `risk_analysis`.

---

## Current Bottlenecks & Future Goals

**Current bottlenecks**
- **Latency**: Each `/run` takes **30–90s** because three LLM agents run sequentially on a local 8B model.
  `/run-watchlist` multiplies this per symbol. The watchlist sweep is also sequential — a natural
  candidate for parallelization (though yfinance rate limits constrain it).
- **Single model, single Ollama**: Only `llama3.1:8b` is verified for native tool/function calling.
  Mistral-class models that can't call tools produce placeholder/fabricated outputs and get flagged by
  post-validation. Ollama cold-start (~5s) occurs when the model was unloaded from VRAM.
- **fragile / unverified tests**: `tests/` are one-off debug scripts (live network, broken imports),
  not a real pytest suite — there is no automated regression safety net.
- **Agentic non-determinism**: Reports/sentiment/signals come from an LLM and rely on heuristic
  post-validation; the math is deterministic but the qualitative layer is not.
- **No rate limiting / job queue**: Long requests hold an HTTP connection; no async task queue /
  background worker decouples them.
- **No vector DB / persistent memory**: CrewAI memory is disabled; no embeddings or retrieval for
  historical context.

**Candidate future goals (for brainstorming)**
- Move long-running `/run` behind a job queue (e.g. Redis/Celery or a task table) so the API returns
  immediately and results are polled — decouples API from 30–90s inference.
- Parallelize watchlist processing within yfinance rate limits.
- Refactor `tests/` into a real pytest suite with mocked yfinance/Ollama for CI regression coverage.
- Add a real CI test/lint job (currently the GH workflow only deploys).
- Evaluate multi-model fallback or tool-calling verification to broaden model support.
- Introduce vector storage + CrewAI memory for cross-run context, and/or a richer data schema with
  relationships between `signals` and `risk_analysis`.
- Instrument observability (trace per-agent latency, tool-call success rate) to guide prompt/agent tuning.
