---
name: stock_ai_crew_structure
description: Explains the layered architecture and directory structure of the stock-ai-crew project. Use this skill when modifying, adding, or debugging features in the stock-ai-crew repository to ensure code is placed in the correct layer.
---

# `stock-ai-crew` Project Structure

This project follows a modular, layered architecture based on standard FastAPI conventions. Always adhere to this structure when adding new code or refactoring existing features.

## Architecture Overview

All application code resides in the `app/` directory. The structure is separated into concerns:

### 1. `app/core/` (Configuration & Shared Resources)
- `config.py`: Handles environment variables, logging setup, and external cache configurations (like `yfinance`).
- `database.py`: Manages the `asyncpg` PostgreSQL connection pool and provides the FastAPI `Depends` dependency (`get_db_connection`).

### 2. `app/models/` (Data Schemas)
- `schemas.py`: Centralized location for all Pydantic models used for request validation and internal data structures.

### 3. `app/services/` (Business Logic)
This directory houses the core business capabilities, split by domain:

#### `app/services/risk_reward/` (Risk & Reward Pipeline)
Handles financial metric computations, LLM reasoning, and DB saving:
- `metrics.py`: Data fetching and deterministic mathematical calculations (Sharpe, Sortino, ATR, VaR).
- `llm.py`: Prompt construction and Ollama API calls.
- `db.py`: Logic for saving risk analysis results to the database.
- `pipeline.py`: The coordinator module tying metrics, LLM, and DB together.

#### `app/services/crew/` (CrewAI Domain)
Houses all CrewAI related files:
- `agents.py`: Agent definitions (Researcher, Analyst, Reporter).
- `tasks.py`: Task definitions.
- `crew.py`: The main CrewAI pipeline assembly.
- `tools/`: Directory containing custom tools used by the agents (e.g., `db_tools.py`, `market_tools.py`).

### 4. `app/api/routers/` (FastAPI Endpoints)
- `analysis.py`: Contains API routes (`/run`, `/run-watchlist`, `/health`). Uses dependency injection for database access.
- Any new API endpoints should be grouped by domain into new router files here.

### 5. `app/main.py` (Entry Point)
- The main FastAPI application setup.
- Responsible for including routers and managing application lifecycle events (like initializing the database pool via `lifespan`).
- Keep this file minimal and free of business logic.

## Guidelines for Modifying Code
- **Do not use a flat structure**: Never place business logic directly in `app/main.py`.
- **Database Access**: Always use `Depends(get_db_connection)` in your router endpoints and pass the connection down to service functions.
- **CrewAI**: Keep all agentic behavior confined to `app/services/crew/`.
- **Deterministic Analytics**: Keep math and analytics confined to `app/services/risk_reward/metrics.py`.
