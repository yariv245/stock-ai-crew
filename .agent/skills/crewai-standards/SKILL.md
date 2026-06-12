# CrewAI Backend Architecture Standards

## Goal
To standardize the creation, execution, and validation of CrewAI agents and tasks, ensuring high performance and type safety for stock analysis workloads.

## Instructions
1. **Agent and Task Definitions:** 
   - Define all AI agents within `app/agents.py`.
   - Define all tasks assigned to these agents within `app/stock_tasks.py`.
2. **Strict Output Typing:** Enforce expected outputs for all tasks by defining strictly typed Pydantic models in `app/models.py`.
3. **Non-Blocking Execution:** When triggering a CrewAI kickoff from a FastAPI endpoint, always use a thread pool (e.g., `asyncio.get_running_loop().run_in_executor`) to prevent blocking the asynchronous event loop.
4. **Pipeline Orchestration:** Assemble the agents and tasks cleanly within `app/crew.py`, keeping the entry point `main.py` clean and focused solely on REST API orchestration and DB access.
5. **Tool Naming Convention:** All custom tools must follow the `[Action][Indicator/Entity]Tool` naming pattern (e.g., `CalculateRSITool`, `FetchADXDataTool`, `EvaluateBoneZoneTool`).

## Constraints
- **NEVER** mix Telegram API logic or user-facing presentation formatting into the CrewAI backend. This layer strictly produces data.
- **NEVER** run `crew.kickoff()` or `crew.kickoff_async()` synchronously on the main FastAPI event loop, as this will stall the entire web server.
- **NEVER** bypass Pydantic models when parsing or returning final results from the LLM.

## Examples
**User Prompt:** "Create a new tool to fetch MACD data."
**Expected Agent Behavior:**
1. The agent creates the tool and names it `FetchMACDDataTool` according to the required naming convention.
2. The agent assigns this tool to the appropriate agent in `app/agents.py`.
