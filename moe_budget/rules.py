"""Paper-primary parameter-free expert-budget rule."""
from __future__ import annotations

import torch


def effective_rank(sorted_demand: torch.Tensor, min_n: int = 1) -> torch.Tensor:
    """Return ``ceil(exp(H(p)))`` for the residual-demand distribution."""
    demand = torch.where(
        torch.isfinite(sorted_demand), sorted_demand, torch.zeros_like(sorted_demand)
    )
    demand = torch.clamp(demand, min=0.0)
    count = demand.shape[0]
    if count <= 1:
        return torch.tensor(min_n, dtype=torch.long, device=demand.device)
    total = demand.sum()
    epsilon = 1e-12
    if total <= epsilon:
        return torch.tensor(min_n, dtype=torch.long, device=demand.device)
    probabilities = demand / total
    entropy = -(probabilities * torch.log(probabilities + epsilon)).sum()
    residual_budget = torch.ceil(torch.exp(entropy)).to(torch.long)
    return torch.clamp(
        residual_budget,
        min=min_n,
        max=torch.tensor(count, dtype=torch.long, device=demand.device),
    )


def apply_rule(
    name: str, sorted_demand: torch.Tensor, min_n: int = 1
) -> torch.Tensor:
    if name != "effective_rank":
        raise KeyError(
            f"unknown auto-B rule {name!r}; this artifact includes only "
            "'effective_rank'"
        )
    return effective_rank(sorted_demand, min_n=min_n)
