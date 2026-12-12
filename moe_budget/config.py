"""Explicit configuration for §3 acceptance-aware expert budgeting.

Design rule of this package: NO environment variables, NO process-global state.
Everything the selector/forward needs travels in a `BudgetConfig` (immutable)
plus a per-attach `BudgetHandle` (mutable runtime state: positions, telemetry).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Mapping, Optional


# Frozen paper-primary selector settings. Keep these in one dependency-light
# module so runners, adapters, and tests cannot silently disagree.
PAPER_PRIMARY_BETA = 0.5
PAPER_PRIMARY_AUTO_B_RULE = "effective_rank"
PAPER_PRIMARY_NORMALIZE_MODE = "dn_sqrt"
PAPER_PRIMARY_DEMAND_SCORE_MODE = "topk_softmax"
PAPER_PRIMARY_ANCHOR_DEPTHS = (0,)


def uses_demand_score(method: str) -> bool:
    """Whether a CLI or internal method label consumes demand scores."""
    return (
        method == "ours" or method.startswith("ours_")
        or method == "aa_fixed_b" or method.startswith("aa_fixed_b_")
        or method == "demand_topb" or method.startswith("demand_topb_")
    )


def paper_primary_demand_score_error(
        method: str, demand_score_mode: str) -> str | None:
    """Return a fail-closed paper-candidate error, if applicable."""
    if (uses_demand_score(method)
            and demand_score_mode != PAPER_PRIMARY_DEMAND_SCORE_MODE):
        return (
            f"paper-citable demand-aware method {method!r} requires "
            f"demand_score_mode={PAPER_PRIMARY_DEMAND_SCORE_MODE!r}, got "
            f"{demand_score_mode!r}"
        )
    return None


@dataclass(frozen=True)
class BudgetConfig:
    """Frozen method configuration (one per experiment cell).

    method:
      - "ours"    : §3 lex-feasible selector (anchor + demand-ranked residual);
                    budget from `auto_b_rule` if set, else τ-coverage at `target_tau`.
      - "masstk_topb": MoE-Spec-B baseline — top-`uniform_b` experts by
                    summed restricted router mass over the current token set.
      - "passthrough": engineering control — attach the backend wrapper but call
                    the original router unchanged.
      - "off"     : no budgeting; attach() in this mode leaves the model untouched.

    accept_rates: {int tree depth -> raw p̂, "default" -> float}. Values must
      be measured on the same EAGLE3 draft structure used by the run.
    """
    method: str = "ours"
    accept_rates: Mapping = field(default_factory=dict)
    beta: float = PAPER_PRIMARY_BETA
    beta_mode: str = "fixed"  # "fixed" | "streaming" (online sqrt(meanB/E);
    #                            beta is then the bootstrap init)
    beta_window: int = 128
    beta_slack: float = 0.02  # acceptance-feedback: target = A_off*(1-slack)
    beta_ctrl_preset: str = "v2"  # "v2" (threshold/asym) | "v2.1" (proportional)
    target_tau: float = 0.7
    auto_b_rule: Optional[str] = PAPER_PRIMARY_AUTO_B_RULE
    normalize_mode: str = PAPER_PRIMARY_NORMALIZE_MODE
    demand_score_mode: str = PAPER_PRIMARY_DEMAND_SCORE_MODE
    anchor_depths: tuple = PAPER_PRIMARY_ANCHOR_DEPTHS
    uniform_b: Optional[int] = None
    mass_renorm: bool = False        # method='masstk_topb' only

    def __post_init__(self):
        if self.method not in (
            "ours", "aa_fixed_b", "passthrough", "off",
            "count_topb", "masstk_topb",
        ):
            raise ValueError(
                "method must be ours|aa_fixed_b|count_topb|masstk_topb|"
                f"passthrough|off, got {self.method!r}"
            )
        if self.beta_mode not in ("fixed", "streaming", "acceptance"):
            raise ValueError(f"beta_mode must be fixed|streaming|acceptance, got {self.beta_mode!r}")
        if self.demand_score_mode not in (
            "indicator_topk",
            "topk_softmax",
            "topk_renorm_softmax",
            "full_softmax",
        ):
            raise ValueError(
                "demand_score_mode must be indicator_topk|topk_softmax|"
                "topk_renorm_softmax|full_softmax, got "
                f"{self.demand_score_mode!r}")
        if self.method in ("aa_fixed_b", "count_topb", "masstk_topb") and not self.uniform_b:
            raise ValueError(f"method={self.method!r} requires uniform_b")
        if self.method in ("ours", "aa_fixed_b"):
            if "default" not in self.accept_rates:
                raise ValueError("accept_rates must contain a 'default' entry")
            if not (0.0 <= float(self.target_tau) <= 1.0):
                raise ValueError(f"target_tau must be in [0,1], got {self.target_tau}")


def load_accept_rates(path: str) -> dict:
    """Load {position_or_depth: p̂} from a JSON file, stripping `_metadata`."""
    with open(path) as f:
        raw = json.load(f)
    out: dict = {}
    for k, v in raw.items():
        if k == "_metadata":
            continue
        out["default" if k == "default" else int(k)] = float(v)
    if "default" not in out:
        raise ValueError(f"accept_rates at {path} missing 'default'")
    return out
