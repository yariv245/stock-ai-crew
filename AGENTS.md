# AGENTS.md — stock-ai-crew

CrewAI multi-agent stock analysis engine (Researcher → Analyst → Reporter) backed by local Ollama `llama3.1:8b`, exposing a FastAPI service. Runs in Docker on a Proxmox homelab.

## Critical: the Python module root is `app/`, not the repo root

All source imports are non-relative (`from core.config`, `from models.schemas`, `from services.crew.crew`). These only resolve when the working directory is `app/`. The Dockerfile does `WORKDIR /app` + `COPY ./app /app` then runs `uvicorn main:app`.

So locally, run from inside `app/` (do NOT use `uvicorn app.main:app` from the repo root — QUICKSTART.md's local run command is wrong/broken):

```powershell
Set-Location app
$env:OLLAMA_URL="http://192.168.0.135:11434"; $env:OLLAMA_MODEL="llama3.1:8b"; $env:POSTGRES_URL="postgresql://stockai:pass@<host>:5432/stockai"
uvicorn main:app --reload --port 8000
```

## Architecture (layered — see `.agents/skills/project_structure/SKILL.md`)

- `app/api/routers/analysis.py` — HTTP endpoints (`/run`, `/run-watchlist`, `/health`). Ticker validation + crews run here.
- `app/core/` — `config.py` (env via `os.getenv`, logging), `database.py` (asyncpg pool, `get_db_connection` dependency).
- `app/services/crew/` — `agents.py`, `tasks.py`, `crew.py`, `tools/`. All agentic behavior lives here.
- `app/services/risk_reward/` — deterministic, non-agentic financial math (`metrics.py`), direct Ollama prompt (`llm.py`), DB save (`db.py`), coordinator (`pipeline.py`).
- `app/models/schemas.py` — Pydantic request/response models.

CONTEXT.md describes an obsolete flat layout (`app/agents.py`, `app/stock_tasks.py`, etc.) — treat it as history, not the current structure.

## Docs / env are stale — trust the code

- Default model in `agents.py:11` is `llama3.1:8b`, not the `mistral:7b-instruct-q4_K_M` in `.env.example`/CONTEXT.md. The model **must** support Ollama native function/tool calling; only `llama3.1:8b` is verified. Do not introduce a model without it (placeholder outputs + validation warnings will result).
- No dotenv / pydantic-settings anywhere. Env is read straight from the process via `os.getenv()`; `.env` only matters because docker-compose sets `env_file: .env`. For local runs you must set vars in the shell yourself.
- `REDIS_URL`, `OLLAMA_MODEL_FAST`, and `NEWS_API_KEY` are in `.env.example`; only `POSTGRES_URL`, `OLLAMA_URL`, `OLLAMA_MODEL` are read by `core/config.py`/`agents.py`. NewsAPI key is read inside `market_tools.get_recent_news`.

## Tests are NOT a real suite

`tests/test_*.py` are one-off debug scripts: they call the live crew / live yfinance, reference broken imports (e.g. `from main import _run_risk_reward_if_needed`, `portalocker`), and are not pytest-discoverable. Do not run `pytest` expecting a suite. Verify changes manually via a live `/run` call against a running service.

## Runtime behavior to respect

- LLM inference is slow: each `/run` takes 30–90s. `run_stock_analysis_crew` is intentionally executed via `loop.run_in_executor(...)` in `analysis.py` to avoid blocking the asyncio loop — keep that pattern for any new blocking crew call.
- Data persistence happens through **two separate paths**:
  - Reporter agent's `save_analysis_results` tool → `analysis_results` + `signals` tables (own asyncpg connection, opened inline).
  - Risk/reward pipeline → `risk_analysis` table, using the FastAPI-injected `db_conn` (asyncpg `Connection`) passed into `run_risk_reward_pipeline`.
- Risk pipeline is **deterministic by design** (bypasses agentic LLM for math; runs only when the crew signal is `BUY` or `HOLD`). Keep heavy math in `risk_reward/metrics.py`, not in agents.
- `crew.py` post-validates LLM output: placeholder detection, symbol-mismatch correction, signal/sentiment normalization (aliases like `long→BUY`), empty-report rejection. Don't remove these guards.

## Database schema (PostgreSQL, tables referenced by code)

`analysis_results(symbol, report, sentiment, created_at)`, `signals(symbol, signal, confidence, created_at)`, `watchlist(symbol)`, `risk_analysis(symbol, analysis, created_at)`. `risk_analysis` DDL is in `migrations/001_create_risk_analysis.sql`; the full DDL set is in QUICKSTART.md §4.

## Deployment

- `.github/workflows/deploy.yml` — builds + deploys via **self-hosted** GH Actions runner on pushes to `master` (creates `.env` from GitHub secrets). Not a CI test pipeline.
- docker-compose maps container port `8000` → host `8001`; Dozzle log viewer on host `8080`.
- Build/run: `docker compose up --build -d`. Rebuild after code changes: `docker compose up --build -d`.
