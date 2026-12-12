"""Small SGLang TopK helpers shared by the EAGLE3 source-native path."""
from __future__ import annotations

from typing import Optional

import torch


def _maybe_cuda_capturing() -> bool:
    return bool(
        torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    )


def _round_nested(tensor: torch.Tensor, ndigits: int = 8):
    data = tensor.detach().to("cpu", torch.float32).tolist()
    if not data:
        return data
    if isinstance(data[0], list):
        return [[round(float(value), ndigits) for value in row] for row in data]
    return [round(float(value), ndigits) for value in data]


def _topk_from_keep_ref(
    router_logits: torch.Tensor,
    keep_expert: torch.Tensor,
    *,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    masked = router_logits.float().masked_fill(
        ~keep_expert.to(torch.bool).unsqueeze(0), float("-inf")
    )
    selected_logits, selected_ids = torch.topk(masked, int(top_k), dim=-1)
    selected_weights = torch.softmax(selected_logits, dim=-1)
    return selected_weights, selected_ids.to(torch.int32)


def _dense_weight_map(
    ids: torch.Tensor, weights: torch.Tensor, num_experts: int
) -> torch.Tensor:
    out = torch.zeros(
        (ids.shape[0], num_experts), dtype=torch.float32, device=ids.device
    )
    out.scatter_add_(1, ids.to(torch.long), weights.float())
    return out


def _topk_output_format(topk_mod):
    from sglang.srt.layers.moe import get_moe_runner_backend
    from sglang.srt.layers.moe.topk import TopKOutputFormat

    config = topk_mod.topk_config
    if config.output_format is not None:
        return config.output_format
    backend = get_moe_runner_backend()
    if backend.is_triton_kernels():
        return TopKOutputFormat.TRITON_KERNEL
    if backend.is_flashinfer_trtllm() or (
        backend.is_flashinfer_mxfp4()
        and not bool(getattr(topk_mod, "is_fp4_experts", False))
    ):
        return TopKOutputFormat.BYPASSED
    return TopKOutputFormat.STANDARD


def _triton_kernel_topk_output_from_keep(
    topk_mod,
    router_logits: torch.Tensor,
    keep_expert: torch.Tensor,
    handle: Optional[object] = None,
):
    from sglang.srt.layers.moe.topk import TritonKernelTopKOutput, routing

    top_k = int(topk_mod.topk_config.top_k)
    if handle is not None:
        topk_ids = handle.topk_ids_buffer(
            int(router_logits.shape[0]), top_k, router_logits.device
        )
    else:
        topk_ids = torch.empty(
            (router_logits.shape[0], top_k),
            dtype=torch.int32,
            device=router_logits.device,
        )
    topk_ids_from_keep = (
        getattr(handle, "_masked_topk_ids_from_keep", None)
        if handle is not None
        else None
    )
    if topk_ids_from_keep is None:
        from .triton_selector import masked_topk_ids_from_keep as topk_ids_from_keep

    routed = topk_ids_from_keep(
        router_logits,
        keep_expert,
        top_k=top_k,
        topk_ids_buffer=topk_ids,
    )
    routing_metadata_path = getattr(handle, "routing_metadata_path", "sglang")
    if (
        routing_metadata_path == "direct"
        and handle is not None
        and bool(topk_mod.topk_config.renormalize)
    ):
        from .sglang_triton_routing import direct_routing_from_topk_ids

        buffers = handle.direct_routing_buffers(
            int(router_logits.shape[0]),
            int(router_logits.shape[1]),
            top_k,
            router_logits.device,
            router_logits.dtype,
        )
        routing_data, gather_idx, scatter_idx = direct_routing_from_topk_ids(
            router_logits,
            routed.topk_ids,
            top_k=top_k,
            buffers=buffers,
        )
    else:
        routing_data, gather_idx, scatter_idx = routing(
            router_logits,
            top_k,
            sm_first=not bool(topk_mod.topk_config.renormalize),
            expt_indx=routed.topk_ids,
        )
    return TritonKernelTopKOutput(routing_data, gather_idx, scatter_idx)


def _natural_union_size_from_logits(
    router_logits: torch.Tensor, *, top_k: int
) -> int:
    ids = torch.topk(router_logits.float(), int(top_k), dim=-1).indices
    return int(torch.unique(ids.reshape(-1)).numel())
