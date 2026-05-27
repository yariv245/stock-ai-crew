import logging
from crewai import Agent
from agents import get_llm
from tools.financial_tools import (
    calculate_upside_downside_ratio,
    calculate_stop_loss_take_profit,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_max_drawdown,
    calculate_value_at_risk,
)
from tools.db_tools import save_risk_analysis

logger = logging.getLogger(__name__)

def create_risk_reward_agent() -> Agent:
    return Agent(
        role="Risk and Reward Analyst",
        goal=(
            "Calculate risk/reward metrics for {symbol} by calling ALL of your tools. "
            "You MUST actually invoke each tool — never skip or simulate them."
        ),
        backstory=(
            "You are a quantitative risk specialist. You NEVER make up data. "
            "You ALWAYS call your tools and report their exact outputs. "
            "If a tool returns an error, report the error — do not fabricate numbers."
        ),
        verbose=True,
        allow_delegation=False,
        max_iter=15,
        tools=[
            calculate_upside_downside_ratio,
            calculate_stop_loss_take_profit,
            calculate_sharpe_ratio,
            calculate_sortino_ratio,
            calculate_max_drawdown,
            calculate_value_at_risk,
            save_risk_analysis,
        ],
        llm=get_llm("OLLAMA_MODEL", "Risk and Reward Analyst")
    )
