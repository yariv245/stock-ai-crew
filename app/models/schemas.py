from pydantic import BaseModel
from typing import Optional

class RunRequest(BaseModel):
    symbol: str

class RiskRewardAnalysis(BaseModel):
    symbol: str
    upside_downside_ratio: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None
    analysis_summary: Optional[str] = None
