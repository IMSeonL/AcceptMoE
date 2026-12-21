"""Triton kernels for AcceptMoE expert-budget selectors.

This module intentionally implements only the kernel-development boundary:

    router logits (T, E) -> keep mask (E,) or final top-k routing tensors

The acceptance-aware auto path takes precomputed per-token demand weights.  The
current default auto-B rule is effective-rank; kneedle remains available for
historical comparisons.  The uniform baseline is a separate top-router-mass
fixed-B selector.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .config import PAPER_PRIMARY_DEMAND_SCORE_MODE

try:  # Triton is optional for the clean package; tests skip when unavailable.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised only on non-Triton installs.
    triton = None
    tl = None


Variant = Literal["threshold", "boost", "iterative"]
AutoBRule = Literal["kneedle", "effective_rank"]
DemandScoreMode = Literal[
    "indicator_topk",
    "topk_softmax",
    "topk_renorm_softmax",
    "full_softmax",
]

_DEMAND_SCORE_MODE_IDS = {
    "indicator_topk": 0,
    "topk_softmax": 1,
    "topk_renorm_softmax": 2,
    "full_softmax": 3,
}

_AUTO_B_RULE_IDS = {
    "kneedle": 0,
    "effective_rank": 1,
}


@dataclass
class TritonSelection:
    """Output of the Triton selector prototype."""

    keep_expert: torch.Tensor          # (E,) bool
    stats: torch.Tensor                # int32 [B, n_anchor, n_residual]
    shortlist: torch.Tensor | None = None
    demand: torch.Tensor | None = None
    anchor_mask: torch.Tensor | None = None

    @property
    def B(self) -> int:
        return int(self.stats[0].item())

    @property
    def n_anchor(self) -> int:
        return int(self.stats[1].item())

    @property
    def n_residual(self) -> int:
        return int(self.stats[2].item())


@dataclass
class TritonTopK:
    """Top-k routing output after applying a global keep-expert mask."""

    topk_weights: torch.Tensor         # (T, top_k) float32
    topk_ids: torch.Tensor             # (T, top_k) int32


@dataclass
class TritonTopKIds:
    """Top-k expert ids after applying a global keep-expert mask."""

    topk_ids: torch.Tensor             # (T, top_k) int32


@dataclass
class TritonCompactTopK:
    """Top-k routing output after applying a compact expert shortlist."""

    topk_weights: torch.Tensor         # (T, top_k) float32
    topk_ids: torch.Tensor             # (T, top_k) int32


def _require_triton() -> None:
    if triton is None or tl is None:
        raise ImportError("triton is required for moe_budget.triton_selector")


def _block_e(E: int) -> int:
    if E <= 0:
        raise ValueError("E must be positive")
    return 1 << (int(E) - 1).bit_length()


def token_weights_from_depth(
    tree_depth: torch.Tensor,
    depth_values: torch.Tensor,
    *,
    beta: float = 0.5,
    values_are_accept_rates: bool = True,
) -> torch.Tensor:
    """Build dn_sqrt per-token weights from a compact depth-value vector.

    ``depth_values[d]`` is usually the measured accept rate for depth ``d``.
    Set ``values_are_accept_rates=False`` when the values are already
    ``accept_rate[d] ** beta``.
    """
    if tree_depth.ndim != 1:
        raise ValueError("tree_depth must have shape (T,)")
    if depth_values.ndim != 1:
        raise ValueError("depth_values must have shape (D,)")
    depth = tree_depth.to(device=depth_values.device, dtype=torch.long)
    if int(depth.max().item()) >= depth_values.numel():
        raise ValueError("depth_values must cover every value in tree_depth")

    base = depth_values[depth].float()
    importance = base.pow(float(beta)) if values_are_accept_rates else base
    unique_depth, depth_counts = torch.unique(depth, return_counts=True)
    count_table = torch.ones(depth_values.numel(), device=depth.device,
                             dtype=torch.float32)
    count_table[unique_depth] = depth_counts.float()
    return importance / torch.sqrt(count_table[depth].clamp(min=1.0))


def precompute_demand_inputs_triton(
    depth: torch.Tensor,
    importance_table: torch.Tensor,
    anchor_table: torch.Tensor,
    *,
    segment_n: int,
    normalize_mode: str,
    token_weights_buffer: torch.Tensor | None = None,
    anchor_tokens_buffer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token demand weights and anchor flags in one Triton launch."""
    _require_triton()
    if depth.ndim != 1:
        raise ValueError("depth must have shape (T,)")
    if importance_table.ndim != 1:
        raise ValueError("importance_table must have shape (D,)")
    if anchor_table.ndim != 1:
        raise ValueError("anchor_table must have shape (D,)")
    if not depth.is_cuda:
        raise ValueError("depth must be a CUDA tensor")
    if int(segment_n) <= 0:
        raise ValueError("segment_n must be positive")
    if normalize_mode not in ("bin", "dn_linear", "dn_sqrt"):
        raise ValueError("normalize_mode must be bin|dn_linear|dn_sqrt")

    T = int(depth.shape[0])
    if T % int(segment_n) != 0:
        raise ValueError("depth length must be a multiple of segment_n")
    depth_in = depth.to(dtype=torch.long).contiguous()
    importance = importance_table.to(
        device=depth.device, dtype=torch.float32).contiguous()
    anchors = anchor_table.to(device=depth.device, dtype=torch.bool).contiguous()
    weights = (token_weights_buffer if token_weights_buffer is not None
               else torch.empty(T, device=depth.device, dtype=torch.float32))
    anchor_tokens = (anchor_tokens_buffer if anchor_tokens_buffer is not None
                     else torch.empty(T, device=depth.device, dtype=torch.bool))
    if weights.shape != (T,) or weights.dtype != torch.float32 or not weights.is_cuda:
        raise ValueError("token_weights_buffer must be CUDA float32 with shape (T,)")
    if (anchor_tokens.shape != (T,)
            or anchor_tokens.dtype != torch.bool
            or not anchor_tokens.is_cuda):
        raise ValueError("anchor_tokens_buffer must be CUDA bool with shape (T,)")

    mode = {"bin": 0, "dn_linear": 1, "dn_sqrt": 2}[normalize_mode]
    block_t = _block_e(int(segment_n))
    _precompute_demand_inputs_kernel[(T // int(segment_n),)](
        depth_in,
        importance,
        anchors,
        weights,
        anchor_tokens,
        T,
        int(segment_n),
        mode,
        BLOCK_T=block_t,
    )
    return weights, anchor_tokens


def precompute_demand_inputs_from_positions_bs1_triton(
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    importance_table: torch.Tensor,
    anchor_table: torch.Tensor,
    *,
    segment_n: int,
    normalize_mode: str,
    token_weights_buffer: torch.Tensor | None = None,
    anchor_tokens_buffer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Graph-friendly demand-input precompute for EAGLE verify, bs=1.

    SGLang CUDA graph replay keeps absolute verify positions and seq_lens in
    graph-resident buffers.  This helper derives the relative tree depth inside
    one Triton launch, avoiding a separately allocated depth tensor in the
    captured forward.
    """
    _require_triton()
    if positions.ndim != 1:
        raise ValueError("positions must have shape (T,)")
    if seq_lens.ndim != 1 or seq_lens.shape[0] != 1:
        raise ValueError("seq_lens must have shape (1,) for bs=1 graph-safe mode")
    if importance_table.ndim != 1:
        raise ValueError("importance_table must have shape (D,)")
    if anchor_table.ndim != 1:
        raise ValueError("anchor_table must have shape (D,)")
    if not positions.is_cuda or not seq_lens.is_cuda:
        raise ValueError("positions and seq_lens must be CUDA tensors")
    if int(segment_n) <= 0:
        raise ValueError("segment_n must be positive")
    if normalize_mode not in ("bin", "dn_linear", "dn_sqrt"):
        raise ValueError("normalize_mode must be bin|dn_linear|dn_sqrt")

    T = int(positions.shape[0])
    if T != int(segment_n):
        raise ValueError(
            "bs=1 graph-safe precompute expects positions length == segment_n")
    if positions.dtype not in (torch.int32, torch.int64):
        # The kernel widens loads to int64, so graph-resident int32 position
        # buffers (SGLang CUDA default) are accepted as-is.
        if torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "positions must be int32/int64 during CUDA graph capture")
        positions = positions.to(dtype=torch.long)
    if seq_lens.dtype not in (torch.int32, torch.int64, torch.long):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("seq_lens must be integer during CUDA graph capture")
        seq_lens = seq_lens.to(dtype=torch.long)

    pos_in = positions.contiguous()
    seq_in = seq_lens.contiguous()
    importance = importance_table.to(
        device=positions.device, dtype=torch.float32).contiguous()
    anchors = anchor_table.to(device=positions.device, dtype=torch.bool).contiguous()
    weights = (token_weights_buffer if token_weights_buffer is not None
               else torch.empty(T, device=positions.device, dtype=torch.float32))
    anchor_tokens = (anchor_tokens_buffer if anchor_tokens_buffer is not None
                     else torch.empty(T, device=positions.device, dtype=torch.bool))
    if weights.shape != (T,) or weights.dtype != torch.float32 or not weights.is_cuda:
        raise ValueError("token_weights_buffer must be CUDA float32 with shape (T,)")
    if (anchor_tokens.shape != (T,)
            or anchor_tokens.dtype != torch.bool
            or not anchor_tokens.is_cuda):
        raise ValueError("anchor_tokens_buffer must be CUDA bool with shape (T,)")

    mode = {"bin": 0, "dn_linear": 1, "dn_sqrt": 2}[normalize_mode]
    _precompute_demand_inputs_from_positions_bs1_kernel[(1,)](
        pos_in,
        seq_in,
        importance,
        anchors,
        weights,
        anchor_tokens,
        int(importance.shape[0]),
        int(segment_n),
        mode,
        BLOCK_T=_block_e(int(segment_n)),
    )
    return weights, anchor_tokens


if triton is not None:

    @triton.jit
    def _precompute_demand_inputs_kernel(
        depth_ptr,
        importance_table_ptr,
        anchor_table_ptr,
        token_weight_ptr,
        anchor_token_ptr,
        T: tl.constexpr,
        SEG_T: tl.constexpr,
        NORMALIZE_MODE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        seg = tl.program_id(0)
        offs = tl.arange(0, BLOCK_T)
        row = seg * SEG_T + offs
        mask = (offs < SEG_T) & (row < T)
        depth = tl.load(depth_ptr + row, mask=mask, other=0).to(tl.int64)
        importance = tl.load(importance_table_ptr + depth, mask=mask, other=0.0)

        counts = tl.full((BLOCK_T,), 1.0, tl.float32)
        if NORMALIZE_MODE != 0:
            counts = tl.zeros((BLOCK_T,), tl.float32)
            for i in tl.static_range(0, BLOCK_T):
                d_i = tl.max(tl.where(offs == i, depth, 0), axis=0)
                active_i = i < SEG_T
                counts += tl.where(mask & active_i & (depth == d_i), 1.0, 0.0)
            counts = tl.maximum(counts, 1.0)

        if NORMALIZE_MODE == 1:
            weights = importance / counts
        elif NORMALIZE_MODE == 2:
            weights = importance / tl.sqrt(counts)
        else:
            weights = importance

        anchor = tl.load(anchor_table_ptr + depth, mask=mask, other=False)
        tl.store(token_weight_ptr + row, weights, mask=mask)
        tl.store(anchor_token_ptr + row, anchor, mask=mask)

    @triton.jit
    def _precompute_demand_inputs_from_positions_bs1_kernel(
        positions_ptr,
        seq_lens_ptr,
        importance_table_ptr,
        anchor_table_ptr,
        token_weight_ptr,
        anchor_token_ptr,
        D: tl.constexpr,
        SEG_T: tl.constexpr,
        NORMALIZE_MODE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_T)
        mask = offs < SEG_T
        seq_len = tl.load(seq_lens_ptr + 0).to(tl.int64)
        abs_pos = tl.load(positions_ptr + offs, mask=mask, other=seq_len).to(tl.int64)
        depth = abs_pos - seq_len
        valid_depth = mask & (depth >= 0)
        clamped_depth = tl.minimum(depth, D - 1)
        safe_depth = tl.where(valid_depth, clamped_depth, 0)
        importance = tl.load(
            importance_table_ptr + safe_depth, mask=valid_depth, other=0.0)

        counts = tl.full((BLOCK_T,), 1.0, tl.float32)
        if NORMALIZE_MODE != 0:
            counts = tl.zeros((BLOCK_T,), tl.float32)
            for i in tl.static_range(0, BLOCK_T):
                d_i = tl.max(tl.where(offs == i, safe_depth, 0), axis=0)
                valid_i = tl.max(
                    tl.where(offs == i, valid_depth.to(tl.int32), 0), axis=0
                ) > 0
                counts += tl.where(
                    valid_depth & valid_i & (safe_depth == d_i), 1.0, 0.0)
            counts = tl.maximum(counts, 1.0)

        if NORMALIZE_MODE == 1:
            weights = importance / counts
        elif NORMALIZE_MODE == 2:
            weights = importance / tl.sqrt(counts)
        else:
            weights = importance

        anchor = tl.load(anchor_table_ptr + safe_depth, mask=valid_depth, other=False)
        tl.store(token_weight_ptr + offs, weights, mask=mask)
        tl.store(anchor_token_ptr + offs, anchor, mask=mask)

    @triton.jit
    def _clear_selector_buffers_kernel(
        demand_ptr,
        anchor_mask_ptr,
        keep_mask_ptr,
        stats_ptr,
        E: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        tl.store(demand_ptr + offs, tl.zeros((BLOCK_E,), tl.float32), mask=mask)
        tl.store(anchor_mask_ptr + offs, tl.zeros((BLOCK_E,), tl.int1), mask=mask)

    @triton.jit
    def _accumulate_topk_kernel(
        logits_ptr,
        token_weight_ptr,
        anchor_token_ptr,
        demand_ptr,
        anchor_mask_ptr,
        T: tl.constexpr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        DEMAND_SCORE_MODE: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        t = tl.program_id(0)
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        vals = tl.load(logits_ptr + t * E + offs, mask=mask,
                       other=-float("inf")).to(tl.float32)
        weight = tl.load(token_weight_ptr + t).to(tl.float32)
        is_anchor = tl.load(anchor_token_ptr + t)

        probs = tl.zeros((BLOCK_E,), tl.float32)
        max_val = tl.max(vals, axis=0)
        if DEMAND_SCORE_MODE != 0:
            exp_vals = tl.exp(vals - max_val)
            denom = tl.sum(exp_vals, axis=0)
            probs = exp_vals / denom

        if DEMAND_SCORE_MODE == 3:
            tl.atomic_add(demand_ptr + offs, weight * probs, sem="relaxed",
                          mask=mask)
            work = vals
            for _ in tl.static_range(0, TOP_K):
                _, idx = tl.max(work, axis=0, return_indices=True)
                valid = idx < E
                tl.store(anchor_mask_ptr + idx, True, mask=is_anchor & valid)
                work = tl.where(offs == idx, -float("inf"), work)
        elif DEMAND_SCORE_MODE == 2:
            work = vals
            topk_denom = tl.full((), 0.0, tl.float32)
            for _ in tl.static_range(0, TOP_K):
                selected_val = tl.max(work, axis=0)
                _, idx = tl.max(work, axis=0, return_indices=True)
                valid = idx < E
                topk_denom += tl.where(
                    valid, tl.exp(selected_val - max_val), 0.0)
                work = tl.where(offs == idx, -float("inf"), work)

            work = vals
            safe_denom = tl.maximum(topk_denom, 1.0e-20)
            for _ in tl.static_range(0, TOP_K):
                selected_val = tl.max(work, axis=0)
                _, idx = tl.max(work, axis=0, return_indices=True)
                valid = idx < E
                contrib = tl.exp(selected_val - max_val) / safe_denom
                tl.atomic_add(demand_ptr + idx, weight * contrib,
                              sem="relaxed", mask=valid)
                tl.store(anchor_mask_ptr + idx, True, mask=is_anchor & valid)
                work = tl.where(offs == idx, -float("inf"), work)
        else:
            work = vals
            for _ in tl.static_range(0, TOP_K):
                _, idx = tl.max(work, axis=0, return_indices=True)
                valid = idx < E
                contrib = 1.0
                if DEMAND_SCORE_MODE == 1:
                    contrib = tl.sum(tl.where(offs == idx, probs, 0.0), axis=0)
                tl.atomic_add(demand_ptr + idx, weight * contrib,
                              sem="relaxed", mask=valid)
                tl.store(anchor_mask_ptr + idx, True, mask=is_anchor & valid)
                work = tl.where(offs == idx, -float("inf"), work)

    @triton.jit
    def _kneedle_stats(
        demand,
        anchor,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        raw = tl.load(demand + offs, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(anchor + offs, mask=mask, other=True)
        d = tl.where(mask & (~a), raw, 0.0)
        d = tl.where(d == d, d, 0.0)  # clear NaN; demand path should be finite.
        d = tl.maximum(d, 0.0)

        residual_total = tl.sum(d, axis=0)
        n_anchor = tl.sum((mask & a).to(tl.int32), axis=0)
        if E <= 1:
            n_rule = tl.full((), 0, tl.int32)
        else:
            cnt = tl.sum((d * (E - 1) > residual_total).to(tl.int32), axis=0)
            n_rule = tl.maximum(cnt, 1)

        min_total_b = TOP_K
        if E < TOP_K:
            min_total_b = E
        min_residual = tl.maximum(min_total_b - n_anchor, 0)
        n_residual = tl.maximum(n_rule, min_residual)
        n_residual = tl.minimum(n_residual, E - n_anchor)
        n_residual = tl.maximum(n_residual, 0)
        n_residual = tl.where(residual_total <= EPS, min_residual, n_residual)
        B = n_anchor + n_residual
        return d, a, mask, n_anchor, n_residual, B

    @triton.jit
    def _effective_rank_stats(
        demand,
        anchor,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        raw = tl.load(demand + offs, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(anchor + offs, mask=mask, other=True)
        d = tl.where(mask & (~a), raw, 0.0)
        d = tl.where(d == d, d, 0.0)
        d = tl.maximum(d, 0.0)

        residual_total = tl.sum(d, axis=0)
        n_anchor = tl.sum((mask & a).to(tl.int32), axis=0)
        if E <= 1:
            n_rule = tl.full((), 0, tl.int32)
        else:
            p = d / tl.maximum(residual_total, 1.0e-12)
            h_terms = tl.where(d > 0.0, p * tl.log(p + 1.0e-12), 0.0)
            effective_rank = tl.exp(-tl.sum(h_terms, axis=0))
            floor_rank = effective_rank.to(tl.int32)
            n_rule = floor_rank + (
                effective_rank > floor_rank.to(tl.float32)).to(tl.int32)
            n_rule = tl.maximum(n_rule, 1)

        min_total_b = TOP_K
        if E < TOP_K:
            min_total_b = E
        min_residual = tl.maximum(min_total_b - n_anchor, 0)
        n_residual = tl.maximum(n_rule, min_residual)
        n_residual = tl.minimum(n_residual, E - n_anchor)
        n_residual = tl.maximum(n_residual, 0)
        n_residual = tl.where(residual_total <= EPS, min_residual, n_residual)
        B = n_anchor + n_residual
        return d, a, mask, n_anchor, n_residual, B

    @triton.jit
    def _finalize_threshold_kernel(
        demand_ptr,
        anchor_mask_ptr,
        keep_mask_ptr,
        stats_ptr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        d, a, mask, n_anchor, n_residual, B = _kneedle_stats(
            demand_ptr, anchor_mask_ptr, E, TOP_K, EPS, BLOCK_E)
        score = tl.where(mask & (~a), d, -float("inf"))
        sorted_score = tl.sort(score, descending=True)
        threshold = tl.max(tl.where(tl.arange(0, BLOCK_E) == n_residual - 1,
                                    sorted_score, -float("inf")), axis=0)
        has_residual = n_residual > 0
        greater = has_residual & (score > threshold)
        n_greater = tl.sum(greater.to(tl.int32), axis=0)
        tie_slots = n_residual - n_greater
        tie = has_residual & (score == threshold)
        tie_rank = tl.cumsum(tie.to(tl.int32), 0)
        residual_keep = greater | (tie & (tie_rank <= tie_slots))
        keep = a | residual_keep
        tl.store(keep_mask_ptr + tl.arange(0, BLOCK_E), keep, mask=mask)
        tl.store(stats_ptr + 0, B)
        tl.store(stats_ptr + 1, n_anchor)
        tl.store(stats_ptr + 2, n_residual)

    @triton.jit
    def _finalize_effective_rank_threshold_kernel(
        demand_ptr,
        anchor_mask_ptr,
        keep_mask_ptr,
        stats_ptr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        d, a, mask, n_anchor, n_residual, B = _effective_rank_stats(
            demand_ptr, anchor_mask_ptr, E, TOP_K, EPS, BLOCK_E)
        score = tl.where(mask & (~a), d, -float("inf"))
        sorted_score = tl.sort(score, descending=True)
        threshold = tl.max(tl.where(tl.arange(0, BLOCK_E) == n_residual - 1,
                                    sorted_score, -float("inf")), axis=0)
        has_residual = n_residual > 0
        greater = has_residual & (score > threshold)
        n_greater = tl.sum(greater.to(tl.int32), axis=0)
        tie_slots = n_residual - n_greater
        tie = has_residual & (score == threshold)
        tie_rank = tl.cumsum(tie.to(tl.int32), 0)
        residual_keep = greater | (tie & (tie_rank <= tie_slots))
        keep = a | residual_keep
        tl.store(keep_mask_ptr + tl.arange(0, BLOCK_E), keep, mask=mask)
        tl.store(stats_ptr + 0, B)
        tl.store(stats_ptr + 1, n_anchor)
        tl.store(stats_ptr + 2, n_residual)

    @triton.jit
    def _finalize_effective_rank_threshold_compact_kernel(
        demand_ptr,
        anchor_mask_ptr,
        keep_mask_ptr,
        shortlist_ids_ptr,
        stats_ptr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        d, a, mask, n_anchor, n_residual, B = _effective_rank_stats(
            demand_ptr, anchor_mask_ptr, E, TOP_K, EPS, BLOCK_E)
        offs = tl.arange(0, BLOCK_E)
        score = tl.where(mask & (~a), d, -float("inf"))
        sorted_score = tl.sort(score, descending=True)
        threshold = tl.max(tl.where(offs == n_residual - 1,
                                    sorted_score, -float("inf")), axis=0)
        has_residual = n_residual > 0
        greater = has_residual & (score > threshold)
        n_greater = tl.sum(greater.to(tl.int32), axis=0)
        tie_slots = n_residual - n_greater
        tie = has_residual & (score == threshold)
        tie_rank = tl.cumsum(tie.to(tl.int32), 0)
        residual_keep = greater | (tie & (tie_rank <= tie_slots))
        keep = mask & (a | residual_keep)
        rank = tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(keep_mask_ptr + offs, keep, mask=mask)
        tl.store(shortlist_ids_ptr + rank, offs, mask=keep)
        tl.store(stats_ptr + 0, B)
        tl.store(stats_ptr + 1, n_anchor)
        tl.store(stats_ptr + 2, n_residual)

    @triton.jit
    def _finalize_threshold_compact_kernel(
        demand_ptr,
        anchor_mask_ptr,
        keep_mask_ptr,
        shortlist_ids_ptr,
        stats_ptr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        d, a, mask, n_anchor, n_residual, B = _kneedle_stats(
            demand_ptr, anchor_mask_ptr, E, TOP_K, EPS, BLOCK_E)
        offs = tl.arange(0, BLOCK_E)
        score = tl.where(mask & (~a), d, -float("inf"))
        sorted_score = tl.sort(score, descending=True)
        threshold = tl.max(tl.where(offs == n_residual - 1,
                                    sorted_score, -float("inf")), axis=0)
        has_residual = n_residual > 0
        greater = has_residual & (score > threshold)
        n_greater = tl.sum(greater.to(tl.int32), axis=0)
        tie_slots = n_residual - n_greater
        tie = has_residual & (score == threshold)
        tie_rank = tl.cumsum(tie.to(tl.int32), 0)
        residual_keep = greater | (tie & (tie_rank <= tie_slots))
        keep = mask & (a | residual_keep)
        rank = tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(keep_mask_ptr + offs, keep, mask=mask)
        tl.store(shortlist_ids_ptr + rank, offs, mask=keep)
        tl.store(stats_ptr + 0, B)
        tl.store(stats_ptr + 1, n_anchor)
        tl.store(stats_ptr + 2, n_residual)

    @triton.jit
    def _fixed_b_stats(
        demand,
        anchor,
        E: tl.constexpr,
        FIXED_B: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        raw = tl.load(demand + offs, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(anchor + offs, mask=mask, other=True)
        d = tl.where(mask & (~a), raw, 0.0)
        d = tl.where(d == d, d, 0.0)
        d = tl.maximum(d, 0.0)

        n_anchor = tl.sum((mask & a).to(tl.int32), axis=0)
        n_residual = tl.maximum(FIXED_B - n_anchor, 0)
        n_residual = tl.minimum(n_residual, E - n_anchor)
        n_residual = tl.maximum(n_residual, 0)
        B = n_anchor + n_residual
        return d, a, mask, n_anchor, n_residual, B

    @triton.jit
    def _finalize_fixed_b_threshold_kernel(
        demand_ptr,
        anchor_mask_ptr,
        keep_mask_ptr,
        stats_ptr,
        E: tl.constexpr,
        FIXED_B: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        d, a, mask, n_anchor, n_residual, B = _fixed_b_stats(
            demand_ptr, anchor_mask_ptr, E, FIXED_B, BLOCK_E)
        score = tl.where(mask & (~a), d, -float("inf"))
        sorted_score = tl.sort(score, descending=True)
        threshold = tl.max(tl.where(tl.arange(0, BLOCK_E) == n_residual - 1,
                                    sorted_score, -float("inf")), axis=0)
        has_residual = n_residual > 0
        greater = has_residual & (score > threshold)
        n_greater = tl.sum(greater.to(tl.int32), axis=0)
        tie_slots = n_residual - n_greater
        tie = has_residual & (score == threshold)
        tie_rank = tl.cumsum(tie.to(tl.int32), 0)
        residual_keep = greater | (tie & (tie_rank <= tie_slots))
        keep = a | residual_keep
        tl.store(keep_mask_ptr + tl.arange(0, BLOCK_E), keep, mask=mask)
        tl.store(stats_ptr + 0, B)
        tl.store(stats_ptr + 1, n_anchor)
        tl.store(stats_ptr + 2, n_residual)

    @triton.jit
    def _finalize_fixed_b_threshold_compact_kernel(
        demand_ptr,
        anchor_mask_ptr,
        keep_mask_ptr,
        shortlist_ids_ptr,
        stats_ptr,
        E: tl.constexpr,
        FIXED_B: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        d, a, mask, n_anchor, n_residual, B = _fixed_b_stats(
            demand_ptr, anchor_mask_ptr, E, FIXED_B, BLOCK_E)
        offs = tl.arange(0, BLOCK_E)
        score = tl.where(mask & (~a), d, -float("inf"))
        sorted_score = tl.sort(score, descending=True)
        threshold = tl.max(tl.where(offs == n_residual - 1,
                                    sorted_score, -float("inf")), axis=0)
        has_residual = n_residual > 0
        greater = has_residual & (score > threshold)
        n_greater = tl.sum(greater.to(tl.int32), axis=0)
        tie_slots = n_residual - n_greater
        tie = has_residual & (score == threshold)
        tie_rank = tl.cumsum(tie.to(tl.int32), 0)
        residual_keep = greater | (tie & (tie_rank <= tie_slots))
        keep = mask & (a | residual_keep)
        rank = tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(keep_mask_ptr + offs, keep, mask=mask)
        tl.store(shortlist_ids_ptr + rank, offs, mask=keep)
        tl.store(stats_ptr + 0, B)
        tl.store(stats_ptr + 1, n_anchor)
        tl.store(stats_ptr + 2, n_residual)

    @triton.jit
    def _finalize_boost_kernel(
        demand_ptr,
        anchor_mask_ptr,
        keep_mask_ptr,
        stats_ptr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        d, a, mask, n_anchor, n_residual, B = _kneedle_stats(
            demand_ptr, anchor_mask_ptr, E, TOP_K, EPS, BLOCK_E)
        final_score = tl.where(mask & a, 1.0e20,
                               tl.where(mask & (~a), d, -float("inf")))
        sorted_score = tl.sort(final_score, descending=True)
        threshold = tl.max(tl.where(tl.arange(0, BLOCK_E) == B - 1,
                                    sorted_score, -float("inf")), axis=0)
        has_any = B > 0
        greater = has_any & (final_score > threshold)
        n_greater = tl.sum(greater.to(tl.int32), axis=0)
        tie_slots = B - n_greater
        tie = has_any & (final_score == threshold)
        tie_rank = tl.cumsum(tie.to(tl.int32), 0)
        keep = greater | (tie & (tie_rank <= tie_slots))
        tl.store(keep_mask_ptr + tl.arange(0, BLOCK_E), keep, mask=mask)
        tl.store(stats_ptr + 0, B)
        tl.store(stats_ptr + 1, n_anchor)
        tl.store(stats_ptr + 2, n_residual)

    @triton.jit
    def _finalize_iterative_kernel(
        demand_ptr,
        anchor_mask_ptr,
        keep_mask_ptr,
        stats_ptr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        d, a, mask, n_anchor, n_residual, B = _kneedle_stats(
            demand_ptr, anchor_mask_ptr, E, TOP_K, EPS, BLOCK_E)
        offs = tl.arange(0, BLOCK_E)
        score = tl.where(mask & (~a), d, -float("inf"))
        tl.store(keep_mask_ptr + offs, a, mask=mask)
        for i in tl.static_range(0, BLOCK_E):
            _, idx = tl.max(score, axis=0, return_indices=True)
            do_select = (i < n_residual) & (idx < E)
            tl.store(keep_mask_ptr + idx, True, mask=do_select)
            score = tl.where(offs == idx, -float("inf"), score)
        tl.store(stats_ptr + 0, B)
        tl.store(stats_ptr + 1, n_anchor)
        tl.store(stats_ptr + 2, n_residual)

    @triton.jit
    def _uniform_softmax_mass_kernel(
        logits_ptr,
        mass_ptr,
        keep_mask_ptr,
        shortlist_ids_ptr,
        stats_ptr,
        T: tl.constexpr,
        E: tl.constexpr,
        B: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        mass = tl.zeros((BLOCK_E,), tl.float32)

        for t in tl.range(0, T):
            vals = tl.load(logits_ptr + t * E + offs,
                           mask=mask,
                           other=-float("inf")).to(tl.float32)
            max_val = tl.max(vals, axis=0)
            exp_vals = tl.exp(vals - max_val)
            denom = tl.sum(exp_vals, axis=0)
            probs = tl.where(denom > 0.0, exp_vals / denom, 0.0)
            mass += tl.where(mask, probs, 0.0)

        score = tl.where(mask, mass, -float("inf"))
        sorted_score = tl.sort(score, descending=True)
        threshold = tl.max(tl.where(offs == B - 1,
                                    sorted_score, -float("inf")), axis=0)
        greater = score > threshold
        n_greater = tl.sum(greater.to(tl.int32), axis=0)
        tie_slots = B - n_greater
        tie = score == threshold
        tie_rank = tl.cumsum(tie.to(tl.int32), 0)
        keep = mask & (greater | (tie & (tie_rank <= tie_slots)))
        rank = tl.cumsum(keep.to(tl.int32), 0) - 1

        tl.store(mass_ptr + offs, mass, mask=mask)
        tl.store(keep_mask_ptr + offs, keep, mask=mask)
        tl.store(shortlist_ids_ptr + rank, offs, mask=keep)
        tl.store(stats_ptr + 0, B)
        tl.store(stats_ptr + 1, 0)
        tl.store(stats_ptr + 2, B)

    @triton.jit
    def _masked_topk_ids_kernel(
        logits_ptr,
        keep_mask_ptr,
        topk_ids_ptr,
        T: tl.constexpr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        t = tl.program_id(0)
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        keep = tl.load(keep_mask_ptr + offs, mask=mask, other=False)
        vals = tl.load(logits_ptr + t * E + offs, mask=mask,
                       other=-float("inf")).to(tl.float32)
        vals = tl.where(mask & keep, vals, -float("inf"))

        for i in tl.static_range(0, TOP_K):
            _, idx = tl.max(vals, axis=0, return_indices=True)
            valid = idx < E
            tl.store(topk_ids_ptr + t * TOP_K + i, idx, mask=valid)
            vals = tl.where(offs == idx, -float("inf"), vals)

    @triton.jit
    def _masked_topk_softmax_kernel(
        logits_ptr,
        keep_mask_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        T: tl.constexpr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        t = tl.program_id(0)
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        keep = tl.load(keep_mask_ptr + offs, mask=mask, other=False)
        vals = tl.load(logits_ptr + t * E + offs, mask=mask,
                       other=-float("inf")).to(tl.float32)
        vals = tl.where(mask & keep, vals, -float("inf"))

        # Store selected logits temporarily in topk_weights, then overwrite them
        # with renormalized softmax weights.  The selected ids are descending by
        # logit, matching the usual fused-topk contract.
        for i in tl.static_range(0, TOP_K):
            val, idx = tl.max(vals, axis=0, return_indices=True)
            valid = idx < E
            tl.store(topk_ids_ptr + t * TOP_K + i, idx, mask=valid)
            tl.store(topk_weights_ptr + t * TOP_K + i, val, mask=valid)
            vals = tl.where(offs == idx, -float("inf"), vals)

        koffs = tl.arange(0, BLOCK_K)
        kmask = koffs < TOP_K
        picked = tl.load(
            topk_weights_ptr + t * TOP_K + koffs,
            mask=kmask,
            other=-float("inf"),
        ).to(tl.float32)
        picked_max = tl.max(picked, axis=0)
        expv = tl.where(kmask, tl.exp(picked - picked_max), 0.0)
        denom = tl.sum(expv, axis=0)
        weights = tl.where(denom > 0.0, expv / denom, 0.0)
        tl.store(topk_weights_ptr + t * TOP_K + koffs, weights, mask=kmask)

    @triton.jit
    def _compact_topk_softmax_kernel(
        logits_ptr,
        shortlist_ids_ptr,
        stats_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        T: tl.constexpr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        t = tl.program_id(0)
        offs = tl.arange(0, BLOCK_B)
        B = tl.load(stats_ptr + 0)
        mask = offs < B
        expert_ids = tl.load(shortlist_ids_ptr + offs, mask=mask, other=0)
        vals = tl.load(logits_ptr + t * E + expert_ids,
                       mask=mask,
                       other=-float("inf")).to(tl.float32)

        koffs = tl.arange(0, BLOCK_K)
        kmask = koffs < TOP_K
        picked_vals = tl.full((BLOCK_K,), -float("inf"), tl.float32)
        picked_ids = tl.full((BLOCK_K,), 0, tl.int32)

        for i in tl.static_range(0, TOP_K):
            val, idx = tl.max(vals, axis=0, return_indices=True)
            valid = idx < B
            expert_id = tl.load(shortlist_ids_ptr + idx, mask=valid, other=0)
            picked_vals = tl.where(koffs == i, val, picked_vals)
            picked_ids = tl.where(koffs == i, expert_id, picked_ids)
            vals = tl.where(offs == idx, -float("inf"), vals)

        picked_max = tl.max(picked_vals, axis=0)
        expv = tl.where(kmask, tl.exp(picked_vals - picked_max), 0.0)
        denom = tl.sum(expv, axis=0)
        weights = tl.where(denom > 0.0, expv / denom, 0.0)
        tl.store(topk_ids_ptr + t * TOP_K + koffs, picked_ids, mask=kmask)
        tl.store(topk_weights_ptr + t * TOP_K + koffs, weights, mask=kmask)

def select_experts_triton(
    router_logits: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    top_k: int,
    anchor_tokens: torch.Tensor | None = None,
    variant: Variant = "threshold",
    auto_b_rule: AutoBRule = "effective_rank",
    demand_score_mode: DemandScoreMode = PAPER_PRIMARY_DEMAND_SCORE_MODE,
    fixed_b: int | None = None,
    return_shortlist: bool = True,
    return_debug: bool = False,
    demand_buffer: torch.Tensor | None = None,
    anchor_buffer: torch.Tensor | None = None,
    keep_buffer: torch.Tensor | None = None,
    shortlist_buffer: torch.Tensor | None = None,
    stats_buffer: torch.Tensor | None = None,
) -> TritonSelection:
    """Run the Triton acceptance-aware selector prototype.

    ``token_weights`` must already be the final demand contribution per token,
    e.g. ``accept_rate[depth] ** beta / sqrt(num_nodes_at_depth)``.
    ``anchor_tokens`` marks root/depth-0 rows whose router top-k experts must be
    kept.  If omitted, only row 0 is treated as the root.

    By default the residual budget is the entropy effective-rank rule.  Pass
    ``auto_b_rule="kneedle"`` for historical comparisons, or pass
    ``fixed_b`` to pin the total AA shortlist budget instead, matching
    ``aa_fixed_b_shortlist``.
    """
    _require_triton()
    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape (T, E)")
    if token_weights.ndim != 1 or token_weights.shape[0] != router_logits.shape[0]:
        raise ValueError("token_weights must have shape (T,)")
    if not router_logits.is_cuda:
        raise ValueError("router_logits must be a CUDA tensor")
    if not token_weights.is_cuda:
        token_weights = token_weights.to(router_logits.device)
    if int(top_k) <= 0:
        raise ValueError("top_k must be positive")

    T, E = router_logits.shape
    if int(top_k) > E:
        raise ValueError("top_k must be <= E")
    if variant not in {"threshold", "boost", "iterative"}:
        raise ValueError("variant must be one of: threshold, boost, iterative")
    if auto_b_rule not in {"kneedle", "effective_rank"}:
        raise ValueError("auto_b_rule must be kneedle|effective_rank")
    if auto_b_rule == "effective_rank" and variant != "threshold":
        raise ValueError("auto_b_rule='effective_rank' supports only threshold variant")
    if fixed_b is not None:
        if variant != "threshold":
            raise ValueError("fixed_b currently supports only threshold variant")
        if int(fixed_b) <= 0:
            raise ValueError("fixed_b must be positive")
        if int(fixed_b) < int(top_k):
            raise ValueError("fixed_b must be >= top_k for direct top-k routing")
    if demand_score_mode not in _DEMAND_SCORE_MODE_IDS:
        raise ValueError(
            "demand_score_mode must be indicator_topk|topk_softmax|"
            "topk_renorm_softmax|full_softmax")

    logits = router_logits.contiguous()
    weights = token_weights.to(device=logits.device, dtype=torch.float32).contiguous()
    if anchor_tokens is None:
        anchor_tokens = torch.zeros(T, device=logits.device, dtype=torch.bool)
        anchor_tokens[0] = True
    elif not anchor_tokens.is_cuda:
        anchor_tokens = anchor_tokens.to(logits.device)
    anchor_tokens = anchor_tokens.to(device=logits.device, dtype=torch.bool).contiguous()

    block_e = _block_e(E)
    demand = (demand_buffer if demand_buffer is not None
              else torch.empty(E, device=logits.device, dtype=torch.float32))
    anchor_mask = (anchor_buffer if anchor_buffer is not None
                   else torch.empty(E, device=logits.device, dtype=torch.bool))
    keep_mask = (keep_buffer if keep_buffer is not None
                 else torch.empty(E, device=logits.device, dtype=torch.bool))
    shortlist_ids = shortlist_buffer
    stats = (stats_buffer if stats_buffer is not None
             else torch.empty(3, device=logits.device, dtype=torch.int32))
    if demand.shape != (E,) or demand.dtype != torch.float32 or not demand.is_cuda:
        raise ValueError("demand_buffer must be CUDA float32 with shape (E,)")
    if anchor_mask.shape != (E,) or anchor_mask.dtype != torch.bool or not anchor_mask.is_cuda:
        raise ValueError("anchor_buffer must be CUDA bool with shape (E,)")
    if keep_mask.shape != (E,) or keep_mask.dtype != torch.bool or not keep_mask.is_cuda:
        raise ValueError("keep_buffer must be CUDA bool with shape (E,)")
    if shortlist_ids is not None and (
            shortlist_ids.shape != (E,)
            or shortlist_ids.dtype != torch.int32
            or not shortlist_ids.is_cuda):
        raise ValueError("shortlist_buffer must be CUDA int32 with shape (E,)")
    if stats.shape != (3,) or stats.dtype != torch.int32 or not stats.is_cuda:
        raise ValueError("stats_buffer must be CUDA int32 with shape (3,)")

    _clear_selector_buffers_kernel[(1,)](demand, anchor_mask, keep_mask, stats,
                                         E, BLOCK_E=block_e)
    _accumulate_topk_kernel[(T,)](logits, weights, anchor_tokens, demand,
                                  anchor_mask, T, E, int(top_k),
                                  _DEMAND_SCORE_MODE_IDS[demand_score_mode],
                                  BLOCK_E=block_e)
    if shortlist_ids is not None:
        if variant != "threshold":
            raise ValueError("shortlist_buffer currently supports threshold variant only")
        if fixed_b is None:
            if auto_b_rule == "effective_rank":
                _finalize_effective_rank_threshold_compact_kernel[(1,)](
                    demand, anchor_mask, keep_mask, shortlist_ids, stats, E,
                    int(top_k), 1.0e-9, BLOCK_E=block_e)
            else:
                _finalize_threshold_compact_kernel[(1,)](
                    demand, anchor_mask, keep_mask, shortlist_ids, stats, E,
                    int(top_k), 1.0e-9, BLOCK_E=block_e)
        else:
            _finalize_fixed_b_threshold_compact_kernel[(1,)](
                demand, anchor_mask, keep_mask, shortlist_ids, stats, E,
                min(int(fixed_b), E), BLOCK_E=block_e)
    elif fixed_b is not None:
        _finalize_fixed_b_threshold_kernel[(1,)](
            demand, anchor_mask, keep_mask, stats, E, min(int(fixed_b), E),
            BLOCK_E=block_e)
    elif auto_b_rule == "effective_rank":
        _finalize_effective_rank_threshold_kernel[(1,)](
            demand, anchor_mask, keep_mask, stats, E, int(top_k), 1.0e-9,
            BLOCK_E=block_e)
    else:
        finalize = {
            "threshold": _finalize_threshold_kernel,
            "boost": _finalize_boost_kernel,
            "iterative": _finalize_iterative_kernel,
        }[variant]
        finalize[(1,)](demand, anchor_mask, keep_mask, stats, E, int(top_k), 1.0e-9,
                       BLOCK_E=block_e)

    shortlist = None
    if return_shortlist:
        if shortlist_ids is not None:
            shortlist = shortlist_ids[: int(stats[0].item())]
        else:
            shortlist = torch.nonzero(keep_mask, as_tuple=False).reshape(-1)
    return TritonSelection(
        keep_expert=keep_mask,
        stats=stats,
        shortlist=shortlist,
        demand=demand if return_debug else None,
        anchor_mask=anchor_mask if return_debug else None,
    )


def uniform_select_experts_triton(
    router_logits: torch.Tensor,
    uniform_b: int,
    *,
    top_k: int,
    return_shortlist: bool = True,
    return_debug: bool = False,
    mass_buffer: torch.Tensor | None = None,
    keep_buffer: torch.Tensor | None = None,
    shortlist_buffer: torch.Tensor | None = None,
    stats_buffer: torch.Tensor | None = None,
) -> TritonSelection:
    """Select top-B experts by summed per-token softmax router mass.

    This is the Triton counterpart of ``uniform_shortlist``:

        torch.topk(torch.softmax(router_logits, dim=-1).sum(dim=0), B)

    Ties are resolved by lower expert id for deterministic output. Production
    router logits are normally non-tied, so this mainly affects contract tests.
    """
    _require_triton()
    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape (T, E)")
    if not router_logits.is_cuda:
        raise ValueError("router_logits must be a CUDA tensor")
    if int(top_k) <= 0:
        raise ValueError("top_k must be positive")
    if int(uniform_b) <= 0:
        raise ValueError("uniform_b must be positive")

    T, E = router_logits.shape
    if int(top_k) > E:
        raise ValueError("top_k must be <= E")
    if int(uniform_b) < int(top_k):
        raise ValueError("uniform_b must be >= top_k for direct top-k routing")
    B = min(int(uniform_b), E)

    logits = router_logits.contiguous()
    mass = (mass_buffer if mass_buffer is not None
            else torch.empty(E, device=logits.device, dtype=torch.float32))
    keep_mask = (keep_buffer if keep_buffer is not None
                 else torch.empty(E, device=logits.device, dtype=torch.bool))
    shortlist_ids = (shortlist_buffer if shortlist_buffer is not None
                     else torch.empty(E, device=logits.device, dtype=torch.int32))
    stats = (stats_buffer if stats_buffer is not None
             else torch.empty(3, device=logits.device, dtype=torch.int32))
    if mass.shape != (E,) or mass.dtype != torch.float32 or not mass.is_cuda:
        raise ValueError("mass_buffer must be CUDA float32 with shape (E,)")
    if keep_mask.shape != (E,) or keep_mask.dtype != torch.bool or not keep_mask.is_cuda:
        raise ValueError("keep_buffer must be CUDA bool with shape (E,)")
    if (shortlist_ids.shape != (E,)
            or shortlist_ids.dtype != torch.int32
            or not shortlist_ids.is_cuda):
        raise ValueError("shortlist_buffer must be CUDA int32 with shape (E,)")
    if stats.shape != (3,) or stats.dtype != torch.int32 or not stats.is_cuda:
        raise ValueError("stats_buffer must be CUDA int32 with shape (3,)")

    _uniform_softmax_mass_kernel[(1,)](
        logits,
        mass,
        keep_mask,
        shortlist_ids,
        stats,
        T,
        E,
        B,
        BLOCK_E=_block_e(E),
    )

    shortlist = None
    if return_shortlist:
        shortlist = shortlist_ids[: int(stats[0].item())]
    return TritonSelection(
        keep_expert=keep_mask,
        stats=stats,
        shortlist=shortlist,
        demand=mass if return_debug else None,
        anchor_mask=None,
    )


def masked_topk_softmax_from_keep(
    router_logits: torch.Tensor,
    keep_expert: torch.Tensor,
    *,
    top_k: int,
    topk_weights_buffer: torch.Tensor | None = None,
    topk_ids_buffer: torch.Tensor | None = None,
) -> TritonTopK:
    """Compute Qwen3-style softmax+renorm top-k within a keep-expert mask.

    This is the direct-output counterpart to:

        masked = router_logits.masked_fill(~keep_expert[None, :], -inf)
        fused_topk(..., masked, renormalize=True)

    It intentionally covers only the simple softmax/renormalize routing used by
    the current Qwen3 SGLang experiments.  More complex TopKConfig variants
    should keep using the conservative mask path.
    """
    _require_triton()
    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape (T, E)")
    if keep_expert.ndim != 1 or keep_expert.shape[0] != router_logits.shape[1]:
        raise ValueError("keep_expert must have shape (E,)")
    if not router_logits.is_cuda:
        raise ValueError("router_logits must be a CUDA tensor")
    if not keep_expert.is_cuda:
        keep_expert = keep_expert.to(router_logits.device)
    if int(top_k) <= 0:
        raise ValueError("top_k must be positive")

    T, E = router_logits.shape
    if int(top_k) > E:
        raise ValueError("top_k must be <= E")
    logits = router_logits.contiguous()
    keep = keep_expert.to(device=logits.device, dtype=torch.bool).contiguous()
    weights = (topk_weights_buffer if topk_weights_buffer is not None
               else torch.empty((T, int(top_k)), device=logits.device,
                                dtype=torch.float32))
    ids = (topk_ids_buffer if topk_ids_buffer is not None
           else torch.empty((T, int(top_k)), device=logits.device,
                            dtype=torch.int32))
    if (weights.shape != (T, int(top_k))
            or weights.dtype != torch.float32
            or not weights.is_cuda):
        raise ValueError(
            "topk_weights_buffer must be CUDA float32 with shape (T, top_k)")
    if (ids.shape != (T, int(top_k))
            or ids.dtype != torch.int32
            or not ids.is_cuda):
        raise ValueError(
            "topk_ids_buffer must be CUDA int32 with shape (T, top_k)")

    _masked_topk_softmax_kernel[(T,)](
        logits, keep, weights, ids, T, E, int(top_k),
        BLOCK_E=_block_e(E), BLOCK_K=_block_e(int(top_k)))
    return TritonTopK(topk_weights=weights, topk_ids=ids)


def masked_topk_ids_from_keep(
    router_logits: torch.Tensor,
    keep_expert: torch.Tensor,
    *,
    top_k: int,
    topk_ids_buffer: torch.Tensor | None = None,
) -> TritonTopKIds:
    """Compute only top-k expert ids within a keep-expert mask.

    This is the metadata-only counterpart used by SGLang's TritonKernel MoE
    path, where ``routing(..., expt_indx=topk_ids)`` recomputes the gate weights
    from logits and consumes only the selected expert ids from this helper.
    """
    _require_triton()
    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape (T, E)")
    if keep_expert.ndim != 1 or keep_expert.shape[0] != router_logits.shape[1]:
        raise ValueError("keep_expert must have shape (E,)")
    if not router_logits.is_cuda:
        raise ValueError("router_logits must be a CUDA tensor")
    if not keep_expert.is_cuda:
        keep_expert = keep_expert.to(router_logits.device)
    if int(top_k) <= 0:
        raise ValueError("top_k must be positive")

    T, E = router_logits.shape
    if int(top_k) > E:
        raise ValueError("top_k must be <= E")
    logits = router_logits.contiguous()
    keep = keep_expert.to(device=logits.device, dtype=torch.bool).contiguous()
    ids = (topk_ids_buffer if topk_ids_buffer is not None
           else torch.empty((T, int(top_k)), device=logits.device,
                            dtype=torch.int32))
    if (ids.shape != (T, int(top_k))
            or ids.dtype != torch.int32
            or not ids.is_cuda):
        raise ValueError(
            "topk_ids_buffer must be CUDA int32 with shape (T, top_k)")

    _masked_topk_ids_kernel[(T,)](
        logits, keep, ids, T, E, int(top_k), BLOCK_E=_block_e(E))
    return TritonTopKIds(topk_ids=ids)


def topk_softmax_from_shortlist(
    router_logits: torch.Tensor,
    shortlist_ids: torch.Tensor,
    stats: torch.Tensor,
    *,
    top_k: int,
    topk_weights_buffer: torch.Tensor | None = None,
    topk_ids_buffer: torch.Tensor | None = None,
) -> TritonCompactTopK:
    """Compute softmax+renorm top-k over a compact expert shortlist.

    ``shortlist_ids`` is the compact output of ``select_experts_triton`` when a
    ``shortlist_buffer`` is provided.  The active length is read from
    ``stats[0]`` on device, so this path avoids a CPU sync on dynamic B.
    """
    _require_triton()
    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape (T, E)")
    if shortlist_ids.ndim != 1:
        raise ValueError("shortlist_ids must have shape (E,)")
    if stats.shape != (3,) or stats.dtype != torch.int32:
        raise ValueError("stats must be int32 with shape (3,)")
    if not router_logits.is_cuda:
        raise ValueError("router_logits must be a CUDA tensor")
    if not shortlist_ids.is_cuda:
        shortlist_ids = shortlist_ids.to(router_logits.device)
    if not stats.is_cuda:
        stats = stats.to(router_logits.device)
    if int(top_k) <= 0:
        raise ValueError("top_k must be positive")

    T, E = router_logits.shape
    if shortlist_ids.shape[0] != E:
        raise ValueError("shortlist_ids must have shape (E,)")
    if int(top_k) > E:
        raise ValueError("top_k must be <= E")

    logits = router_logits.contiguous()
    shortlist = shortlist_ids.to(device=logits.device, dtype=torch.int32).contiguous()
    stats = stats.to(device=logits.device, dtype=torch.int32).contiguous()
    weights = (topk_weights_buffer if topk_weights_buffer is not None
               else torch.empty((T, int(top_k)), device=logits.device,
                                dtype=torch.float32))
    ids = (topk_ids_buffer if topk_ids_buffer is not None
           else torch.empty((T, int(top_k)), device=logits.device,
                            dtype=torch.int32))
    if (weights.shape != (T, int(top_k))
            or weights.dtype != torch.float32
            or not weights.is_cuda):
        raise ValueError(
            "topk_weights_buffer must be CUDA float32 with shape (T, top_k)")
    if (ids.shape != (T, int(top_k))
            or ids.dtype != torch.int32
            or not ids.is_cuda):
        raise ValueError(
            "topk_ids_buffer must be CUDA int32 with shape (T, top_k)")

    _compact_topk_softmax_kernel[(T,)](
        logits, shortlist, stats, weights, ids, T, E, int(top_k),
        BLOCK_B=_block_e(E), BLOCK_K=_block_e(int(top_k)))
    return TritonCompactTopK(topk_weights=weights, topk_ids=ids)
