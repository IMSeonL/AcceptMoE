"""Direct SGLang TritonKernel routing metadata from precomputed top-k ids.

The source-native EAGLE3 path already computes the final expert ids selected
under the effective-rank expert mask.  SGLang's generic ``routing`` helper can
consume those ids, but it still goes through a broader metadata path.  This
module keeps the logic-preserving optimized bridge we measured as useful:

    router_logits + topk_ids -> RoutingData/GatherIndx/ScatterIndx

It intentionally does not contain the failed compact-E, direct-ragged, or
dense/tail scheduler experiments.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised only on non-Triton installs.
    triton = None
    tl = None


@dataclass
class DirectRoutingBuffers:
    col_sum: torch.Tensor
    col_off: torch.Tensor
    gate_scal: torch.Tensor
    combine_indx: torch.Tensor
    dispatch_indx: torch.Tensor


def _require_triton() -> None:
    if triton is None or tl is None:
        raise ImportError("triton is required for direct SGLang routing metadata")


def _block_n(n: int) -> int:
    if n <= 0:
        raise ValueError("n must be positive")
    return 1 << (int(n) - 1).bit_length()


def make_direct_routing_buffers(
    *,
    T: int,
    E: int,
    top_k: int,
    device: torch.device,
    gate_dtype: torch.dtype = torch.float32,
) -> DirectRoutingBuffers:
    n_pairs = int(T) * int(top_k)
    return DirectRoutingBuffers(
        col_sum=torch.empty(E, device=device, dtype=torch.int32),
        col_off=torch.empty(E, device=device, dtype=torch.int32),
        gate_scal=torch.empty(n_pairs, device=device, dtype=gate_dtype),
        combine_indx=torch.empty(n_pairs, device=device, dtype=torch.int32),
        dispatch_indx=torch.empty(n_pairs, device=device, dtype=torch.int32),
    )


if triton is not None:

    @triton.jit
    def _expert_count_prefix_from_ids_kernel(
        ids_ptr,
        col_sum_ptr,
        col_off_ptr,
        N_PAIRS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        expert = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        active = offs < N_PAIRS
        ids = tl.load(ids_ptr + offs, mask=active, other=-1).to(tl.int32)
        count = tl.sum((active & (ids == expert)).to(tl.int32), axis=0)
        prefix = tl.sum((active & (ids < expert)).to(tl.int32), axis=0)
        tl.store(col_sum_ptr + expert, count)
        tl.store(col_off_ptr + expert, prefix)

    @triton.jit
    def _group_pairs_by_expert_with_gate_kernel(
        logits_ptr,
        ids_ptr,
        col_off_ptr,
        combine_ptr,
        dispatch_ptr,
        gate_scal_ptr,
        E: tl.constexpr,
        TOP_K: tl.constexpr,
        N_PAIRS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        expert = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        active = offs < N_PAIRS
        ids = tl.load(ids_ptr + offs, mask=active, other=-1).to(tl.int32)
        match = active & (ids == expert)
        row = offs // TOP_K
        row_base = row * TOP_K

        max_val = tl.full((BLOCK_N,), -float("inf"), tl.float32)
        for rank in tl.static_range(0, TOP_K):
            rank_ids = tl.load(
                ids_ptr + row_base + rank,
                mask=match,
                other=0,
            ).to(tl.int32)
            vals = tl.load(
                logits_ptr + row * E + rank_ids,
                mask=match,
                other=-float("inf"),
            ).to(tl.float32)
            max_val = tl.maximum(max_val, vals)

        denom = tl.zeros((BLOCK_N,), tl.float32)
        for rank in tl.static_range(0, TOP_K):
            rank_ids = tl.load(
                ids_ptr + row_base + rank,
                mask=match,
                other=0,
            ).to(tl.int32)
            vals = tl.load(
                logits_ptr + row * E + rank_ids,
                mask=match,
                other=-float("inf"),
            ).to(tl.float32)
            denom += tl.where(match, tl.exp(vals - max_val), 0.0)

        current_vals = tl.load(
            logits_ptr + row * E + ids,
            mask=match,
            other=-float("inf"),
        ).to(tl.float32)
        gate = tl.exp(current_vals - max_val) / tl.maximum(denom, 1.0e-20)

        local_rank = tl.cumsum(match.to(tl.int32), 0) - 1
        out_pos = tl.load(col_off_ptr + expert) + local_rank
        tl.store(combine_ptr + out_pos, offs, mask=match)
        tl.store(dispatch_ptr + offs, out_pos, mask=match)
        tl.store(gate_scal_ptr + out_pos, gate, mask=match)


def direct_routing_from_topk_ids(
    router_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    top_k: int,
    buffers: DirectRoutingBuffers,
):
    """Build TritonKernel MoE routing metadata from precomputed top-k ids."""
    _require_triton()
    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape (T, E)")
    if topk_ids.ndim != 2:
        raise ValueError("topk_ids must have shape (T, top_k)")
    T, E = router_logits.shape
    if topk_ids.shape != (T, int(top_k)):
        raise ValueError("topk_ids shape mismatch")
    if topk_ids.dtype != torch.int32:
        raise ValueError("topk_ids must be int32")
    if buffers.gate_scal.dtype != router_logits.dtype:
        raise ValueError("gate buffers must match router_logits dtype")

    from triton_kernels.matmul_ogs import GatherIndx, RoutingData, ScatterIndx
    from triton_kernels.tensor import make_ragged_tensor_metadata

    n_pairs = T * int(top_k)
    ids = topk_ids.contiguous()
    logits = router_logits.contiguous()
    block_pairs = _block_n(n_pairs)

    _expert_count_prefix_from_ids_kernel[(E,)](
        ids,
        buffers.col_sum,
        buffers.col_off,
        n_pairs,
        BLOCK_N=block_pairs,
    )
    _group_pairs_by_expert_with_gate_kernel[(E,)](
        logits,
        ids,
        buffers.col_off,
        buffers.combine_indx,
        buffers.dispatch_indx,
        buffers.gate_scal,
        E,
        int(top_k),
        n_pairs,
        BLOCK_N=block_pairs,
    )

    ragged_metadata = make_ragged_tensor_metadata(buffers.col_sum, n_pairs)
    routing_data = RoutingData(
        buffers.gate_scal,
        ragged_metadata.slice_sizes,
        E,
        int(top_k),
        ragged_metadata,
    )
    gather_indx = GatherIndx(buffers.combine_indx, buffers.dispatch_indx)
    scatter_indx = ScatterIndx(buffers.dispatch_indx, buffers.combine_indx)
    return routing_data, gather_indx, scatter_indx
