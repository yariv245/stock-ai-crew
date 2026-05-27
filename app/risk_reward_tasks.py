from crewai import Task
from pydantic import BaseModel, Field

class RiskRewardTaskOutput(BaseModel):
    symbol: str = Field(..., description="The stock symbol")
    analysis: str = Field(..., description="The complete risk/reward analysis text")

def create_risk_reward_task(agent, symbol: str) -> Task:
    return Task(
        description=(
            f"You MUST use your tools to calculate risk/reward metrics for {symbol}. "
            f"Step 1: Call the 'Calculate Upside/Downside Ratio' tool with symbol='{symbol}'. "
            f"Step 2: Call the 'Calculate Stop-Loss/Take-Profit Levels' tool with symbol='{symbol}'. "
            f"Step 3: Call the 'Calculate Sharpe Ratio' tool with symbol='{symbol}'. "
            f"Step 4: Call the 'Calculate Sortino Ratio' tool with symbol='{symbol}'. "
            f"Step 5: Call the 'Calculate Maximum Drawdown' tool with symbol='{symbol}'. "
            f"Step 6: Call the 'Calculate Value at Risk' tool with symbol='{symbol}'. "
            f"Step 7: Call the 'Save Risk Analysis Results' tool with symbol='{symbol}' "
            f"and analysis=<your compiled analysis text>. "
            f"Compile ALL tool outputs into your final answer. "
            f"Do NOT make up or estimate any numbers. "
            f"Do NOT say you cannot call tools — you CAN and MUST call them. "
            f"Do NOT apologize or explain limitations — just call the tools."
        ),
        expected_output=(
            f"Risk/reward analysis for {symbol} containing: "
            f"1) The actual upside/downside ratio from the tool. "
            f"2) Real stop-loss and take-profit levels from the tool. "
            f"3) Actual Sharpe ratio from the tool. "
            f"4) Actual Sortino ratio from the tool. "
            f"5) Actual max drawdown from the tool. "
            f"6) Actual Value at Risk (VaR) from the tool. "
            f"7) Confirmation of database save from the tool. "
            f"All numbers must come directly from tool outputs — no placeholders."
        ),
        agent=agent,
        output_pydantic=RiskRewardTaskOutput
    )
