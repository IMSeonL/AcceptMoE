"""§3 commitment-weighted expert selector — pure-tensor, zero env, zero globals.

Faithful implementation of the paper's AcceptMoE verifier selector, with all
configuration carried by explicit `BudgetConfig` fields and telemetry left to
the caller.

Selector spec (paper §3, default `PAPER_PRIMARY_DEMAND_SCORE_MODE = "topk_softmax"`):
  A := ∪_{t: pos_t ∈ anchor_depths} TopK_k(r(t,·))            (root anchor, kept in S)
  u_e = Σ_t (p̂(pos_t)^β / √N_{pos_t}) · r(t,e) · 1[e ∈ TopK_k(r(t,·))]
  Non-anchor experts are ranked by u_e; the non-anchor count n_residual is set
  by the effective-rank rule ⌈exp(H(q))⌉ (paper Eq. 6), or fixed via an
  explicit budget B (AcceptMoE-B) / optional diagnostic sizing rules.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from .config import PAPER_PRIMARY_DEMAND_SCORE_MODE
from .rules import apply_rule

_NORMALIZE_MODES = ("bin", "dn_linear", "dn_sqrt", "cap_k")
_DEMAND_SCORE_MODES = (
    "indicator_topk",
    "topk_softmax",
    "topk_renorm_softmax",
    "full_softmax",
)


def build_accept_table(accept_rates: Mapping, max_pos: int, *,
                       dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """position/depth -> raw p̂ lookup table over [0, max_pos] (default-filled)."""
    default_p = float(accept_rates["default"])
    table = torch.full((max_pos + 1,), default_p, dtype=dtype, device=device)
    for k, v in accept_rates.items():
        if k == "default":
            continue
        ki = int(k)
        if 0 <= ki <= max_pos:
            table[ki] = float(v)
    return table


def build_demand(routing_weights: torch.Tensor, positions: torch.Tensor,
                 accept_rates: Mapping, beta: float, k: int,
                 normalize_mode: str,
                 demand_score_mode: str = PAPER_PRIMARY_DEMAND_SCORE_MODE) -> torch.Tensor:
    """(E,) demand vector (all four demand-score modes)."""
    if normalize_mode not in _NORMALIZE_MODES:
        raise ValueError(f"unknown normalize_mode={normalize_mode!r}; "
                         f"expected one of {_NORMALIZE_MODES}")
    if demand_score_mode not in _DEMAND_SCORE_MODES:
        raise ValueError(f"unknown demand_score_mode={demand_score_mode!r}; "
                         f"expected one of {_DEMAND_SCORE_MODES}")
    T, E = routing_weights.shape
    default_p = float(accept_rates["default"])
    device, dtype = routing_weights.device, routing_weights.dtype
    topk_vals, topk_idx = torch.topk(routing_weights, k, dim=1)  # (T, k)

    max_pos = int(positions.max().item())
    accept_table = build_accept_table(accept_rates, max_pos, dtype=dtype, device=device)
    importance = accept_table[positions.to(device)] ** beta  # (T,)

    if normalize_mode == "cap_k":
        unique_pos, _ = torch.unique(positions, return_counts=True)
        demand = torch.zeros(E, dtype=dtype, device=device)
        for d_int in unique_pos.tolist():
            mask_d = positions == d_int
            if not bool(mask_d.any()):
                continue
            flat = topk_idx[mask_d].reshape(-1)
            count_d = torch.zeros(E, dtype=dtype, device=device)
            count_d.scatter_add_(0, flat, torch.ones_like(flat, dtype=dtype))
            count_d = torch.clamp(count_d, max=k)
            wt_d = float(accept_rates.get(int(d_int), default_p)) ** beta
            demand = demand + wt_d * count_d
        return demand

    if normalize_mode == "bin":
        eff_w = importance
    else:
        unique_pos, pos_counts = torch.unique(positions, return_counts=True)
        nd_table = torch.zeros(max_pos + 1, dtype=dtype, device=device)
        nd_table[unique_pos] = pos_counts.to(dtype)
        nd_per_token = nd_table[positions.to(device)].clamp(min=1.0)
        eff_w = (importance / nd_per_token if normalize_mode == "dn_linear"
                 else importance / torch.sqrt(nd_per_token))

    demand = torch.zeros(E, dtype=dtype, device=device)
    if demand_score_mode == "full_softmax":
        demand = demand + (routing_weights * eff_w.unsqueeze(1)).sum(dim=0)
        return demand

    flat_idx = topk_idx.reshape(-1)
    if demand_score_mode == "indicator_topk":
        per_expert_w = eff_w.unsqueeze(1).expand(T, k)
    elif demand_score_mode == "topk_softmax":
        per_expert_w = eff_w.unsqueeze(1) * topk_vals
    else:
        denom = topk_vals.sum(dim=1, keepdim=True).clamp(min=torch.finfo(dtype).tiny)
        per_expert_w = eff_w.unsqueeze(1) * (topk_vals / denom)
    demand.scatter_add_(0, flat_idx, per_expert_w.reshape(-1))
    return demand


@dataclass
class ShortlistResult:
    shortlist: torch.Tensor        # (B,) int64, sorted ascending
    n_residual: torch.Tensor       # scalar long
    anchor: torch.Tensor           # (|A|,) int64, sorted ascending
    sorted_demand: torch.Tensor    # (E,) residual demand desc, -inf→0 (telemetry)

    @property
    def B(self) -> int:
        return int(self.shortlist.numel())


def select_experts(routing_weights: torch.Tensor, positions: torch.Tensor, *,
                   accept_rates: Mapping, beta: float, k: int,
                   target_tau: float, auto_b_rule: str | None,
                   anchor_depths: tuple = (0,),
                   normalize_mode: str = "dn_sqrt",
                   demand_score_mode: str = PAPER_PRIMARY_DEMAND_SCORE_MODE) -> ShortlistResult:
    """Shortlist construction with all configuration as explicit arguments.

    routing_weights: (T, E) full softmax over experts (fp32 recommended).
    positions: (T,) long — EAGLE tree depth per token.
    """
    if "default" not in accept_rates:
        raise ValueError("accept_rates must contain a 'default' entry")
    if normalize_mode not in _NORMALIZE_MODES:
        raise ValueError(f"unknown normalize_mode={normalize_mode!r}")
    if demand_score_mode not in _DEMAND_SCORE_MODES:
        raise ValueError(f"unknown demand_score_mode={demand_score_mode!r}")

    T, E = routing_weights.shape
    device = routing_weights.device
    positions = positions.to(device=device, dtype=torch.long)

    # ----- Anchor mask (sentinel-padded scatter; no bool-index sync) -----
    _, topk_idx = torch.topk(routing_weights, k, dim=1)
    anchor_mask_tokens = torch.zeros(T, dtype=torch.bool, device=device)
    for d in anchor_depths:
        anchor_mask_tokens = anchor_mask_tokens | (positions == d)
    sentinel = torch.full_like(topk_idx, E)
    masked_ids = torch.where(anchor_mask_tokens.unsqueeze(1), topk_idx, sentinel)
    A_padded = torch.zeros(E + 1, dtype=torch.bool, device=device)
    flat_ids = masked_ids.reshape(-1)
    A_padded.scatter_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.bool))
    A_mask = A_padded[:E]

    # ----- Demand -----
    demand = build_demand(routing_weights, positions, accept_rates, beta, k,
                          normalize_mode, demand_score_mode)

    A_mask_f = A_mask.to(demand.dtype)
    f_A = (demand * A_mask_f).sum()
    f_max_total = demand.sum()
    A_size = A_mask_f.sum().to(torch.long)

    # ----- Residual sort + cumsum -----
    NEG_INF = float("-inf")
    demand_residual = demand.masked_fill(A_mask, NEG_INF)
    sorted_demand, sorted_idx = torch.sort(demand_residual, descending=True)
    sorted_demand_clean = torch.where(
        torch.isinf(sorted_demand), torch.zeros_like(sorted_demand), sorted_demand)
    cumsum = torch.cumsum(sorted_demand_clean, dim=0)

    eps_residual = 1e-9
    f_max_residual = torch.clamp(f_max_total - f_A, min=eps_residual)
    threshold = target_tau * f_max_residual

    if target_tau == 0.0 and auto_b_rule is None:
        n_residual = torch.zeros((), dtype=torch.long, device=device)
        shortlist_sorted = torch.nonzero(A_mask, as_tuple=False).reshape(-1)
        return ShortlistResult(shortlist_sorted, n_residual, shortlist_sorted,
                               sorted_demand_clean)

    # ----- Budget: explicit auto-B rule, else τ-coverage searchsorted -----
    if auto_b_rule:
        # apply_rule raises KeyError on unknown rules — FAIL-CLOSED by
        # construction (no silent tau fallback to a different policy).
        n_residual_search = apply_rule(auto_b_rule, sorted_demand_clean,
                                       min_n=1).to(torch.long)
        # Structural feasibility floor: without anchors, an aggressive rule can
        # return B < top_k, which makes the downstream mask zero out some of
        # the router-selected experts. Keep rule math pure and enforce the
        # model top-k floor at the selector boundary.
        min_total_b = min(int(k), int(E))
        min_residual = torch.clamp(
            torch.tensor(min_total_b, dtype=torch.long, device=device) - A_size,
            min=0)
        n_residual_search = torch.maximum(n_residual_search, min_residual)
    else:
        n_residual_search = torch.searchsorted(cumsum, threshold) + 1

    cap_F = E - A_size
    n_residual = torch.minimum(n_residual_search, cap_F)
    n_residual = torch.clamp(n_residual, min=0)
    anchor_covers_all = f_max_total <= f_A + eps_residual
    zero_fallback = min_residual if auto_b_rule is not None else torch.zeros_like(n_residual)
    n_residual = torch.where(anchor_covers_all, zero_fallback, n_residual)

    # ----- S = A ∪ top-n_residual residual experts -----
    pos_arange = torch.arange(E, device=device)
    select_pos_mask = (pos_arange < n_residual) & ~torch.isinf(sorted_demand)
    temp_mask = torch.zeros(E, dtype=torch.bool, device=device)
    temp_mask.scatter_(0, sorted_idx, select_pos_mask)
    S_mask = A_mask | temp_mask

    shortlist_sorted = torch.nonzero(S_mask, as_tuple=False).reshape(-1)
    anchor_sorted = torch.nonzero(A_mask, as_tuple=False).reshape(-1)
    return ShortlistResult(shortlist_sorted, n_residual, anchor_sorted,
                           sorted_demand_clean)


def uniform_shortlist(routing_weights: torch.Tensor, b: int) -> torch.Tensor:
    """Full-softmax reading of MoE-Spec Eq. 5: top-b experts by summed full-softmax mass (sorted ascending).

    NOTE: This is the weaker full-softmax diagnostic variant (69.3% 12-pair mean
    accuracy), NOT the paper's Table 1 MoE-Spec-B baseline. For the paper's
    stronger top-k-restricted MoE-Spec-B baseline (88.15% mean), see
    `masstk_topb_keep`.
    """
    E = routing_weights.shape[1]
    idx = torch.topk(routing_weights.sum(dim=0), min(int(b), E)).indices
    return torch.sort(idx.to(torch.long))[0]


# splitmix64 constants, written signed because torch int64 is signed and its
# multiply wraps -- which is exactly the arithmetic the mixer wants.
_SPLITMIX_GOLD = -7046029254386353131   # 0x9E3779B97F4A7C15
_SPLITMIX_M1 = -4658895280553007687     # 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = -7723592293110705685     # 0x94D049BB133111EB


def _logical_rshift(z: torch.Tensor, n: int) -> torch.Tensor:
    """torch's >> on int64 is arithmetic; splitmix needs the logical shift."""
    return (z >> n) & ((1 << (64 - n)) - 1)


def _splitmix64(z: torch.Tensor) -> torch.Tensor:
    """Counter-based PRNG: pure tensor ops, no RNG state, graph-capturable."""
    z = z * _SPLITMIX_GOLD
    z = (z ^ _logical_rshift(z, 30)) * _SPLITMIX_M1
    z = (z ^ _logical_rshift(z, 27)) * _SPLITMIX_M2
    return z ^ _logical_rshift(z, 31)


def count_topb_keep(router_logits: torch.Tensor, *, top_k: int, b: int,
                    votes_buffer: torch.Tensor,
                    keep_buffer: torch.Tensor) -> torch.Tensor:
    """BASELINE: keep the top-b experts by top-k activation vote count.

    The naive counting baseline: every draft token casts k binary votes for
    the experts its router actually routes to, and the b most-voted experts
    are kept. Distinct from `uniform_shortlist` (the full-softmax reading of
    MoE-Spec Eq. 5, which is moved by the diffuse tail *outside* each token's
    top-k), from `masstk_topb_keep` (the paper's Table 1 top-k-restricted
    MoE-Spec-B baseline), and from `select_experts` (which aggregates
    commitment-weighted top-k router mass and sizes the expert set via
    effective rank).

    Votes are small integers, so ties are the common case rather than a
    corner. `votes * E - id` is strictly ordered -- E*(v+1) - (E-1) > E*v --
    so votes dominate and ties fall to the lower expert id with no dependence
    on sort stability, matching the convention `uniform_select_experts_triton`
    documents. E * max_votes stays exact in fp32 at paper scale.

    Graph-safe: `scatter_add_` rather than `bincount`, whose CUDA kernel syncs
    to size its output.
    """
    E = router_logits.shape[1]
    b = min(int(b), E)
    idx = torch.topk(router_logits, min(int(top_k), E), dim=1).indices.reshape(-1)
    votes = votes_buffer.zero_()
    votes.scatter_add_(0, idx, torch.ones_like(idx, dtype=votes.dtype))
    key = votes * E - torch.arange(E, device=votes.device, dtype=votes.dtype)
    keep = keep_buffer.zero_()
    return keep.scatter_(0, torch.topk(key, b).indices, True)


def random_topb_keep(router_logits: torch.Tensor, *, top_k: int, b: int,
                     seed: int, counter: torch.Tensor,
                     keep_buffer: torch.Tensor,
                     within_union: bool = True) -> torch.Tensor:
    """BASELINE: keep b experts drawn uniformly at random.

    `within_union=True` (the paper's control) draws from the block's natural
    top-k union U_nat, i.e. exactly the experts some draft token wants, so
    only the *ranking* is randomised. This is the arm that answers "is the
    gain from the ranking, or merely from restricting to the union?".

    Drawing from all E instead is a far weaker statement: a token then retains
    about k*b/E of its k experts, a floor already implied by the fixed-B
    sweep. It is kept only as an annotated reference point.

    When |U_nat| <= b the draw returns a superset of the union. That is
    deliberate and inert: every token's whole top-k is then kept, so the
    masked top-k equals the unmasked one whatever else is in the keep set.

    `counter` is a device tensor incremented here, NOT a Python int: under
    CUDA graph capture a Python counter freezes at its capture value and every
    replayed block would redraw the identical subset. Reproducibility across
    runs still holds -- the draw is a pure function of (seed, counter) and the
    protocol pins greedy decoding at num_concurrent=1.
    """
    E = router_logits.shape[1]
    b = min(int(b), E)
    counter.add_(1)
    ids = torch.arange(E, device=router_logits.device, dtype=torch.int64)
    score = (_splitmix64(counter * 1000003 + ids + int(seed) * 2654435761)
             & 0x7FFFFFFF).to(torch.float32)
    if within_union:
        idx = torch.topk(
            router_logits, min(int(top_k), E), dim=1).indices.reshape(-1)
        in_union = torch.zeros(E, dtype=torch.bool, device=score.device)
        in_union.scatter_(0, idx, True)
        score = torch.where(in_union, score, score.new_full((), -1.0))
    keep = keep_buffer.zero_()
    return keep.scatter_(0, torch.topk(score, b).indices, True)


def masstk_topb_keep(router_logits: torch.Tensor, *, top_k: int, b: int,
                     mass_buffer: torch.Tensor, keep_buffer: torch.Tensor,
                     renorm: bool = False) -> torch.Tensor:
    """MoE-Spec Eq.5 with g_i(h_t) read as the SPARSE post-top-k gate.

    Identical to `uniform_shortlist` except for the aggregation set: the
    router mass is accumulated only over the experts each token actually
    selects, which is what `routing_weights` denotes everywhere in the MoE
    serving stacks. `renorm=True` additionally divides by the kept mass, the
    form Qwen3's reference implementation produces.

    Consequence worth stating: the shortlist can no longer contain an expert
    outside the block's natural top-k union, so the budget is never spent on
    an expert no draft token wants -- the failure mode that makes the
    full-softmax reading score level with a random draw.

    Graph-safe: fixed shapes throughout, no data-dependent sizing, no host
    sync. `mass_buffer` is the shared float32 (E,) demand buffer.
    """
    E = router_logits.shape[1]
    b = min(int(b), E)
    probs = torch.softmax(router_logits.float(), dim=-1)
    vals, idx = torch.topk(probs, min(int(top_k), E), dim=1)
    if renorm:
        vals = vals / vals.sum(dim=1, keepdim=True).clamp(min=1e-20)
    mass = mass_buffer.zero_()
    mass.scatter_add_(0, idx.reshape(-1), vals.reshape(-1).to(mass.dtype))
    keep = keep_buffer.zero_()
    return keep.scatter_(0, torch.topk(mass, b).indices, True)


def demand_topb_shortlist(routing_weights: torch.Tensor,
                          positions: torch.Tensor, accept_rates,
                          beta: float, k: int, b: int,
                          normalize_mode: str = "dn_sqrt",
                          demand_score_mode: str = PAPER_PRIMARY_DEMAND_SCORE_MODE) -> torch.Tensor:
    """Ablation control (budget-matched, no anchor):
    acceptance-weighted demand ranking, FIXED budget b, NO anchor.
    Closes the "no-anchor spent +2 experts" caveat: same demand criterion as
    select_experts but the budget is pinned, so any accuracy gap vs the
    anchored method at the same B is attributable to the anchor."""
    demand = build_demand(routing_weights, positions, accept_rates, beta, k,
                          normalize_mode, demand_score_mode)
    E = demand.shape[0]
    idx = torch.topk(demand, min(int(b), E)).indices
    return torch.sort(idx.to(torch.long))[0]


def anchor_uniform_shortlist(routing_weights: torch.Tensor,
                             positions: torch.Tensor, k: int, b: int,
                             anchor_depths: tuple = (0,)) -> torch.Tensor:
    """Ablation arm: depth-0 anchor plus uniform expert selection.
    residual fill to a fixed total budget b.

    Isolates §3's two mechanisms: keeps the lex anchor A (TopK_k of every
    anchor-depth token — IDENTICAL construction to select_experts) but ranks
    the residual by summed router mass (the MoE-Spec uniform criterion)
    instead of acceptance-weighted demand. If accuracy ~ ours, the anchor
    alone explains the safety; if ~ uniform, the demand ranking matters.

    A ⊆ S always (lex feasibility): if |A| >= b the shortlist is exactly A
    (budget overrun recorded by the caller via telemetry B=|S|, same
    convention as select_experts' anchor_covers_all regime).
    """
    T, E = routing_weights.shape
    device = routing_weights.device
    positions = positions.to(device=device, dtype=torch.long)

    # anchor mask — verbatim from select_experts (sentinel-padded scatter)
    _, topk_idx = torch.topk(routing_weights, k, dim=1)
    anchor_mask_tokens = torch.zeros(T, dtype=torch.bool, device=device)
    for d in anchor_depths:
        anchor_mask_tokens = anchor_mask_tokens | (positions == d)
    sentinel = torch.full_like(topk_idx, E)
    masked_ids = torch.where(anchor_mask_tokens.unsqueeze(1), topk_idx, sentinel)
    A_padded = torch.zeros(E + 1, dtype=torch.bool, device=device)
    flat_ids = masked_ids.reshape(-1)
    A_padded.scatter_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.bool))
    A_mask = A_padded[:E]

    # residual: uniform criterion (summed router mass), anchors excluded
    mass = routing_weights.sum(dim=0).masked_fill(A_mask, float("-inf"))
    n_residual = int(max(0, min(int(b) - int(A_mask.sum().item()), E)))
    S_mask = A_mask.clone()
    if n_residual > 0:
        fill_idx = torch.topk(mass, n_residual).indices
        S_mask[fill_idx] = True
    return torch.nonzero(S_mask, as_tuple=False).reshape(-1)


def aa_fixed_b_shortlist(routing_weights: torch.Tensor,
                         positions: torch.Tensor, accept_rates,
                         beta: float, k: int, b: int,
                         anchor_depths: tuple = (0,),
                         normalize_mode: str = "dn_sqrt",
                         demand_score_mode: str = PAPER_PRIMARY_DEMAND_SCORE_MODE) -> torch.Tensor:
    """AA at a FIXED total budget b (speedup-branch fixed-B sweep).

    depth-0 anchor (IDENTICAL construction to select_experts) + acceptance-
    weighted DEMAND residual fill to a fixed total budget b — i.e. the §3 method
    but with the budget PINNED instead of set by the auto-B rule / τ-coverage.
    Used to test whether AA preserves acceptance/quality BELOW the natural expert
    union and beats uniform / demand_topb / anchor_uniform at the SAME b.

    A ⊆ S always (lex feasibility): if |A| >= b the shortlist is exactly A
    (overrun recorded by the caller via telemetry B=|S|, same convention as
    select_experts' anchor_covers_all regime). Differs from anchor_uniform_
    shortlist only in the residual ranking criterion (demand vs summed mass).
    """
    T, E = routing_weights.shape
    device = routing_weights.device
    positions = positions.to(device=device, dtype=torch.long)

    # anchor mask — verbatim from select_experts (sentinel-padded scatter)
    _, topk_idx = torch.topk(routing_weights, k, dim=1)
    anchor_mask_tokens = torch.zeros(T, dtype=torch.bool, device=device)
    for d in anchor_depths:
        anchor_mask_tokens = anchor_mask_tokens | (positions == d)
    sentinel = torch.full_like(topk_idx, E)
    masked_ids = torch.where(anchor_mask_tokens.unsqueeze(1), topk_idx, sentinel)
    A_padded = torch.zeros(E + 1, dtype=torch.bool, device=device)
    flat_ids = masked_ids.reshape(-1)
    A_padded.scatter_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.bool))
    A_mask = A_padded[:E]

    # residual: acceptance-weighted demand (anchors excluded), fill to b
    demand = build_demand(routing_weights, positions, accept_rates, beta, k,
                          normalize_mode, demand_score_mode)
    demand_residual = demand.masked_fill(A_mask, float("-inf"))
    n_residual = int(max(0, min(int(b) - int(A_mask.sum().item()), E)))
    S_mask = A_mask.clone()
    if n_residual > 0:
        fill_idx = torch.topk(demand_residual, n_residual).indices
        S_mask[fill_idx] = True
    return torch.nonzero(S_mask, as_tuple=False).reshape(-1)
