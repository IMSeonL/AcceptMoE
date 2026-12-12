"""moe_budget - acceptance-aware MoE expert budgeting core.

Active public API for the EAGLE3 path:
    BudgetConfig, load_accept_rates                                (config)
    select_experts                                                  (selector)
    Telemetry                                                       (telemetry)
"""
from .config import BudgetConfig, load_accept_rates
from .selector import ShortlistResult, select_experts
from .telemetry import Telemetry

__all__ = [
    "BudgetConfig", "load_accept_rates", "ShortlistResult", "select_experts",
    "Telemetry",
]
__version__ = "1.0.0"
