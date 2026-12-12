"""Source-native SGLang EAGLE3 TopK integration.

This module is imported by a small SGLang source patch. It keeps the native
EAGLE execution shape:

    Qwen3MoeForCausalLM.forward
      -> EAGLE target-verify forward_context
      -> Qwen3MoeSparseMoeBlock
      -> SGLang TopK.forward_cuda
      -> maybe_topk_forward here
      -> stock SGLang FusedMoE

The v1 contract is intentionally narrow: bs=1 EAGLE verify blocks, Qwen3-MoE
softmax+renormalized TopK, Triton selector, direct TopK output.  Supported
methods: ``ours`` (auto_b_rule ``effective_rank`` primary, ``kneedle``
historical), ``aa_fixed_b``, ``uniform`` (MoE-Spec baseline), ``passthrough``.

EAGLE tree depth varies per verify forward: depth = positions - seq_len. The per-token
demand weights are therefore recomputed each verify forward by a graph-safe
Triton launch that reads the graph-resident ``positions``/``seq_lens`` buffers
(`precompute_demand_inputs_from_positions_bs1_triton`).
"""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager, nullcontext
from typing import Iterator, Optional

import torch

from .attach_sglang import (
    SglangBudgetHandle,
    _record_telemetry,
    _standard_topk_output,
    _supports_direct_topk,
    budget_config_from_raw,
    eagle_verify_block_n,
)
from .selector import (aa_fixed_b_shortlist, count_topb_keep,
                       masstk_topb_keep, random_topb_keep,
                       select_experts, uniform_shortlist)
from . import _sglang_helpers as _helpers
from .telemetry import Telemetry


_ACTIVE_HANDLE: Optional[SglangBudgetHandle] = None

def _note_output_path(handle: SglangBudgetHandle, path_name: str) -> None:
    """Branch-hit evidence for the TopK output dispatch.

    Under CUDA graph the Python dispatch runs only at capture time, so a
    capture-time hit proves the captured graph replays that branch; eager
    runs count every call.  The first hit per (path, capture) key is logged
    so every budgeted server log carries hard evidence of which output path
    is active (TRITON_KERNEL direct routing vs STANDARD masked topk).
    """
    counts = getattr(handle, "_output_path_counts", None)
    if counts is None:
        counts = {}
        handle._output_path_counts = counts
    key = f"{path_name}::capture" if _helpers._maybe_cuda_capturing() else path_name
    counts[key] = counts.get(key, 0) + 1
    if counts[key] == 1:
        print(
            "[moe_budget/sglang-eagle-source] OUTPUT_PATH "
            f"{key} method={handle.cfg.method} "
            f"routing_metadata_path={handle.routing_metadata_path}",
            flush=True,
        )


def init_budget_handle(model, config) -> Optional[SglangBudgetHandle]:
    raw = getattr(config, "moe_budget", None)
    if not raw or raw.get("method", "off") == "off":
        return None
    if raw.get("integration_mode") != "source_native":
        return None

    cfg = budget_config_from_raw(raw)
    if not (cfg.method in ("uniform", "aa_fixed_b", "passthrough",
                           "count_topb", "random_topb", "masstk_topb")
            or (cfg.method == "ours"
                and cfg.auto_b_rule in ("kneedle", "effective_rank"))):
        raise ValueError(
            "source_native v1 supports only method='ours' with "
            "auto_b_rule='kneedle' or 'effective_rank', method='aa_fixed_b', "
            "method='uniform', method='count_topb', method='random_topb', "
            "method='masstk_topb', or method='passthrough'")
    if raw.get("mode", "fast") != "fast":
        raise ValueError("source_native v1 requires mode='fast'")

    passthrough = cfg.method == "passthrough"
    handle = SglangBudgetHandle(
        model,
        cfg,
        mode="fast",
        selector_backend=("pytorch" if passthrough
                          else raw.get("selector_backend", "triton")),
        triton_variant=raw.get("triton_variant", "threshold"),
        topk_path=("mask" if passthrough else raw.get("topk_path", "direct")),
        precompute_mode=raw.get("precompute_mode", "inline"),
        integration_mode="native_topk",
        graph_safe=bool(raw.get("graph_safe", True)),
        selector_verify_path=raw.get("selector_verify_path"),
    )
    if not handle.graph_safe:
        raise ValueError("source_native v1 requires graph_safe=true")
    if not passthrough:
        if handle.selector_backend != "triton" or handle.topk_path != "direct":
            raise ValueError(
                "source_native v1 requires selector_backend='triton' "
                "and topk_path='direct'")
        if handle.triton_variant != "threshold":
            raise ValueError("source_native v1 requires threshold Triton selector")

    handle.telemetry_path = raw.get("telemetry_path")
    if handle.telemetry_path:
        # Telemetry is only intended for eager/non-graph analysis runs.  The
        # runner enforces that contract so production graph capture stays clean.
        handle.telemetry = Telemetry()
    handle._eagle_seq_lens = None
    handle._eagle_debug_path = (
        raw.get("debug_compare_path") or raw.get("selector_verify_path"))
    handle._eagle_debug_max_cases = int(
        raw.get("debug_compare_max_cases", 0) or 0)
    handle._eagle_debug_cases_seen = 0
    handle._eagle_debug_mismatch_count = 0
    handle._analysis_record_natural_union = bool(
        raw.get("analysis_record_natural_union", False))
    handle.routing_metadata_path = raw.get(
        "routing_metadata_path",
        os.environ.get("MOE_BUDGET_ROUTING_METADATA_PATH", "direct"),
    )
    if handle.routing_metadata_path not in ("sglang", "direct"):
        raise ValueError(
            "routing_metadata_path must be 'sglang' or 'direct', got "
            f"{handle.routing_metadata_path!r}")
    print(
        "[moe_budget/sglang-eagle-source] ATTACHED "
        f"method={cfg.method} rule={cfg.auto_b_rule} "
        f"uniform_b={cfg.uniform_b} "
        f"demand_score_mode={cfg.demand_score_mode} "
        f"normalize_mode={cfg.normalize_mode} "
        f"anchor_depths={tuple(cfg.anchor_depths)} "
        f"selector={handle.selector_backend} "
        f"topk_path={handle.topk_path} "
        f"routing_metadata_path={handle.routing_metadata_path} "
        f"graph_safe={handle.graph_safe} "
        f"analysis_record_natural_union={handle._analysis_record_natural_union}",
        flush=True,
    )
    return handle


def _debug_compare_topk(
    handle: SglangBudgetHandle,
    topk_mod,
    *,
    router_logits: torch.Tensor,
    top_k: int,
    demand_vector: torch.Tensor | None,
    sel,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> None:
    """Record live Triton-vs-PyTorch comparisons for source-native EAGLE.

    This intentionally synchronizes tensors and writes JSONL.  It is enabled
    only by explicit debug config and skipped during CUDA graph capture.
    Depth is derived from the live absolute positions and seq_len exactly as
    the graph-safe precompute kernel derives it.
    """
    if handle.cfg.method in ("count_topb", "random_topb", "masstk_topb"):
        return          # baselines have no Triton counterpart to certify
    path = getattr(handle, "_eagle_debug_path", None)
    max_cases = int(getattr(handle, "_eagle_debug_max_cases", 0) or 0)
    if not path or max_cases <= 0:
        return
    if int(getattr(handle, "_eagle_debug_cases_seen", 0)) >= max_cases:
        return
    if _helpers._maybe_cuda_capturing():
        return

    positions = handle._positions
    seq_lens = getattr(handle, "_eagle_seq_lens", None)
    token_weights = handle._token_weights
    anchor_tokens = handle._anchor_tokens
    if positions is None or seq_lens is None:
        return
    if (handle.cfg.method in ("ours", "aa_fixed_b")
            and (token_weights is None or anchor_tokens is None)):
        return

    with torch.no_grad():
        depth = positions.long() - seq_lens.long()[0]
        probs = torch.softmax(router_logits.float(), dim=-1)
        if handle.cfg.method == "uniform":
            ref_shortlist = uniform_shortlist(probs, handle.cfg.uniform_b)
            py_B = int(ref_shortlist.numel())
            py_n_anchor = 0
            py_n_residual = py_B
        elif handle.cfg.method == "aa_fixed_b":
            ref_shortlist = aa_fixed_b_shortlist(
                probs,
                depth,
                accept_rates=handle.cfg.accept_rates,
                beta=handle.cfg.beta,
                k=int(top_k),
                b=int(handle.cfg.uniform_b),
                anchor_depths=handle.cfg.anchor_depths,
                normalize_mode=handle.cfg.normalize_mode,
                demand_score_mode=handle.cfg.demand_score_mode,
            )
            token_topk = torch.topk(probs, int(top_k), dim=1).indices
            anchor_mask = anchor_tokens.to(dtype=torch.bool)
            if bool(anchor_mask.any()):
                py_n_anchor = int(torch.unique(
                    token_topk[anchor_mask].reshape(-1)).numel())
            else:
                py_n_anchor = 0
            py_B = int(ref_shortlist.numel())
            py_n_residual = max(0, py_B - py_n_anchor)
        else:
            ref = select_experts(
                probs,
                depth,
                accept_rates=handle.cfg.accept_rates,
                beta=handle.cfg.beta,
                k=int(top_k),
                target_tau=handle.cfg.target_tau,
                auto_b_rule=handle.cfg.auto_b_rule,
                anchor_depths=handle.cfg.anchor_depths,
                normalize_mode=handle.cfg.normalize_mode,
                demand_score_mode=handle.cfg.demand_score_mode,
            )
            ref_shortlist = ref.shortlist
            py_B = int(ref.shortlist.numel())
            py_n_anchor = int(ref.anchor.numel())
            py_n_residual = int(ref.n_residual.item())
        py_keep = torch.zeros(router_logits.shape[1],
                              dtype=torch.bool,
                              device=router_logits.device)
        py_keep[ref_shortlist.to(device=router_logits.device,
                                 dtype=torch.long)] = True
        ref_weights, ref_ids = _helpers._topk_from_keep_ref(
            router_logits, py_keep, top_k=int(top_k))
        triton_keep = sel.keep_expert.to(torch.bool)
        keep_equal = bool(torch.equal(triton_keep, py_keep))
        topk_ids_equal = bool(torch.equal(topk_ids.to(torch.int32), ref_ids))
        triton_weight_map = _helpers._dense_weight_map(
            topk_ids, topk_weights, router_logits.shape[1])
        ref_weight_map = _helpers._dense_weight_map(
            ref_ids, ref_weights, router_logits.shape[1])
        topk_weight_map_allclose = bool(torch.allclose(
            triton_weight_map,
            ref_weight_map,
            rtol=1e-5,
            atol=1e-6,
        ))
        max_weight_map_diff = float(
            (triton_weight_map - ref_weight_map).abs().max().item())
        ok = keep_equal and topk_weight_map_allclose

        # Independent normalization witness.  This deliberately rebuilds the
        # expected per-token weights from the live depth histogram and frozen
        # accept-rate table instead of calling either precompute implementation.
        # Source-native EAGLE is bs=1, so N_d is the count in this verify block.
        depth_list = depth.detach().to("cpu", torch.long).tolist()
        depth_hist = {}
        for item in depth_list:
            key = str(int(item))
            depth_hist[key] = depth_hist.get(key, 0) + 1
        expected_values = []
        for item in depth_list:
            rate = float(handle.cfg.accept_rates.get(
                int(item), handle.cfg.accept_rates["default"]))
            value = rate ** float(handle.cfg.beta)
            count = depth_hist[str(int(item))]
            if handle.cfg.normalize_mode == "dn_linear":
                value /= count
            elif handle.cfg.normalize_mode == "dn_sqrt":
                value /= count ** 0.5
            expected_values.append(value)
        expected_token_weights = torch.tensor(
            expected_values, device=token_weights.device, dtype=torch.float32)
        actual_token_weights = token_weights.float()
        weight_abs = (actual_token_weights - expected_token_weights).abs()
        weight_rel = weight_abs / expected_token_weights.abs().clamp_min(1e-30)
        max_token_weight_abs_error = float(weight_abs.max().item())
        max_token_weight_rel_error = float(weight_rel.max().item())

        demand_vector_hash = None
        if demand_vector is not None:
            demand_bytes = demand_vector.detach().to(
                "cpu", torch.float32).contiguous().numpy().tobytes()
            demand_vector_hash = hashlib.sha256(demand_bytes).hexdigest()
        shortlist_values = ref_shortlist.detach().to(
            "cpu", torch.long).tolist()
        shortlist_hash = hashlib.sha256(json.dumps(
            shortlist_values, separators=(",", ":")).encode()).hexdigest()
        ok = ok and max_token_weight_abs_error <= 1e-6
        if not ok:
            handle._eagle_debug_mismatch_count += 1

        handle._eagle_debug_cases_seen += 1
        case_id = int(handle._eagle_debug_cases_seen)
        keep_diff = torch.nonzero(
            triton_keep ^ py_keep, as_tuple=False).reshape(-1)
        record = {
            "case_id": case_id,
            "status": "pass" if ok else "mismatch",
            "layer_id": getattr(topk_mod, "layer_id", None),
            "T": int(router_logits.shape[0]),
            "E": int(router_logits.shape[1]),
            "top_k": int(top_k),
            "method": handle.cfg.method,
            "demand_score_mode": handle.cfg.demand_score_mode,
            "normalize_mode": handle.cfg.normalize_mode,
            "auto_b_rule": handle.cfg.auto_b_rule,
            "keep_equal": keep_equal,
            "topk_ids_equal": topk_ids_equal,
            "topk_weight_map_allclose": topk_weight_map_allclose,
            "max_weight_map_diff": max_weight_map_diff,
            "mismatch_count_so_far": int(handle._eagle_debug_mismatch_count),
            "triton_B": int(sel.stats[0].item()),
            "py_B": py_B,
            "triton_n_anchor": int(sel.stats[1].item()),
            "py_n_anchor": py_n_anchor,
            "triton_n_residual": int(sel.stats[2].item()),
            "py_n_residual": py_n_residual,
            "keep_diff": keep_diff.detach().to("cpu", torch.long).tolist(),
            "positions": positions.detach().to("cpu", torch.long).tolist(),
            "seq_len": int(seq_lens.long()[0].item()),
            "depth": depth.detach().to("cpu", torch.long).tolist(),
            "depth_histogram": depth_hist,
            "N_d": depth_hist,
            "kernel_token_weights": _helpers._round_nested(token_weights),
            "pytorch_expected_token_weights": _helpers._round_nested(
                expected_token_weights),
            "max_token_weight_abs_error": max_token_weight_abs_error,
            "max_token_weight_rel_error": max_token_weight_rel_error,
            "demand_vector_hash": demand_vector_hash,
            "shortlist_hash": shortlist_hash,
            "selected_B": int(sel.stats[0].item()),
            "kernel_vs_pytorch_selector_equal": keep_equal,
            "token_weights": (
                None if token_weights is None else _helpers._round_nested(token_weights)),
            "anchor_tokens": (
                None if anchor_tokens is None else anchor_tokens.detach().to(
                    "cpu", torch.bool).tolist()),
            "py_shortlist": ref_shortlist.detach().to(
                "cpu", torch.long).tolist(),
            "triton_shortlist": torch.nonzero(
                triton_keep, as_tuple=False).reshape(-1).detach().to(
                    "cpu", torch.long).tolist(),
        }

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    if not ok:
        print(
            "[moe_budget/sglang-eagle-source] DEBUG_MISMATCH "
            f"case={case_id} keep_equal={keep_equal} "
            f"ids_equal={topk_ids_equal} "
            f"weight_map_equal={topk_weight_map_allclose} "
            f"max_weight_map_diff={max_weight_map_diff:.3e}",
            flush=True,
        )


@contextmanager
def forward_context(
    handle: Optional[SglangBudgetHandle],
    forward_batch,
) -> Iterator[None]:
    global _ACTIVE_HANDLE
    if handle is None:
        with nullcontext():
            yield
        return

    previous = _ACTIVE_HANDLE
    active = False
    try:
        n = eagle_verify_block_n(forward_batch)
        if n is None:
            handle.set_positions_from_absolute_bs1(None, None, None)
            handle._eagle_seq_lens = None
        else:
            handle.set_positions_from_absolute_bs1(
                forward_batch.positions,
                forward_batch.seq_lens,
                int(n),
            )
            handle._eagle_seq_lens = forward_batch.seq_lens
            active = True
        _ACTIVE_HANDLE = handle if active else previous
        yield
    finally:
        _ACTIVE_HANDLE = previous
        handle.set_positions(None)
        handle._eagle_seq_lens = None


def maybe_topk_forward(
    topk_mod,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    num_token_non_padded=None,
    expert_location_dispatch_info=None,
):
    handle = _ACTIVE_HANDLE
    if handle is None or handle._positions is None:
        return None
    if handle.cfg.method == "passthrough":
        return None
    if handle.cfg.method not in ("ours", "aa_fixed_b", "uniform",
                                 "count_topb", "random_topb",
                                 "masstk_topb"):
        raise RuntimeError(
            "source_native TopK currently supports method='ours', "
            "method='aa_fixed_b', method='uniform', method='count_topb', "
            "method='random_topb', or method='masstk_topb' only")
    if not _supports_direct_topk(topk_mod.topk_config):
        raise RuntimeError(
            "source_native TopK currently supports only simple softmax "
            "renormalized TopK configs")

    T, E = router_logits.shape
    n = int(handle._block_n)
    if T != n:
        raise RuntimeError(
            f"source_native TopK expected one bs=1 block T=n={n}, got T={T}")
    if (handle.cfg.method in ("ours", "aa_fixed_b")
            and (handle._token_weights is None or handle._anchor_tokens is None)):
        raise RuntimeError(
            "source_native TopK missing precomputed token weights")

    top_k = int(topk_mod.topk_config.top_k)

    buffers = handle.triton_buffers(E, router_logits.device)
    if handle.cfg.method in ("ours", "aa_fixed_b"):
        sel = handle._select_experts_triton(
            router_logits,
            handle._token_weights,
            top_k=top_k,
            anchor_tokens=handle._anchor_tokens,
            variant=handle.triton_variant,
            auto_b_rule=(
                (handle.cfg.auto_b_rule or "effective_rank")
                if handle.cfg.method == "ours"
                else "kneedle"),
            demand_score_mode=handle.cfg.demand_score_mode,
            fixed_b=(handle.cfg.uniform_b
                     if handle.cfg.method == "aa_fixed_b" else None),
            return_shortlist=False,
            demand_buffer=buffers["demand_buffer"],
            anchor_buffer=buffers["anchor_buffer"],
            keep_buffer=buffers["keep_buffer"],
            stats_buffer=buffers["stats_buffer"],
        )
    elif handle.cfg.method in ("count_topb", "masstk_topb"):
        # Reference baselines. Only the keep set differs: everything below
        # consumes sel.keep_expert alone, so the masking, the renormalised
        # top-k and the whole numeric path stay identical to the 'ours' arm.
        from .triton_selector import TritonSelection
        b_fixed = min(int(handle.cfg.uniform_b), E)
        if handle.cfg.method == "count_topb":
            keep_mask = count_topb_keep(
                router_logits, top_k=top_k, b=b_fixed,
                votes_buffer=buffers["demand_buffer"],
                keep_buffer=buffers["keep_buffer"])
        else:
            keep_mask = masstk_topb_keep(
                router_logits, top_k=top_k, b=b_fixed,
                mass_buffer=buffers["demand_buffer"],
                keep_buffer=buffers["keep_buffer"],
                renorm=bool(handle.cfg.mass_renorm))
        stats = buffers["stats_buffer"]
        stats.zero_()
        # fill_ takes the scalar as a kernel argument; `stats[0] = b_fixed`
        # would be a CPU->CUDA copy, which capture rejects outright.
        stats[:1].fill_(b_fixed)    # |S| is the fixed budget; n_anchor stays 0
        sel = TritonSelection(keep_expert=keep_mask, stats=stats,
                              shortlist=None, demand=None, anchor_mask=None)
    else:
        raise ValueError(
            f"unsupported moe_budget method in source_native path: "
            f"{handle.cfg.method!r}"
        )
    if handle.telemetry is not None:
        stats = sel.stats
        natural_B = None
        if getattr(handle, "_analysis_record_natural_union", False):
            natural_B = _helpers._natural_union_size_from_logits(
                router_logits, top_k=top_k)
        _record_telemetry(
            handle,
            B=int(stats[0].item()),
            n_anchor=int(stats[1].item()),
            T=n,
            beta=(
                handle.cfg.beta
                if handle.cfg.method in ("ours", "aa_fixed_b")
                else None),
            natural_B=natural_B,
            layer_id=getattr(topk_mod, "_acceptmoe_layer_id", None),
        )
        if handle.telemetry_path:
            from .attach_sglang import _dump_sidecar
            _dump_sidecar(handle)

    from sglang.srt.layers.moe.topk import TopKOutputFormat
    output_format = _helpers._topk_output_format(topk_mod)
    if output_format == TopKOutputFormat.TRITON_KERNEL:
        _note_output_path(handle, "triton_kernel_direct")
        return _helpers._triton_kernel_topk_output_from_keep(
            topk_mod, router_logits, sel.keep_expert, handle)
    if output_format == TopKOutputFormat.BYPASSED:
        from sglang.srt.layers.moe.topk import BypassedTopKOutput

        _note_output_path(handle, "bypassed_masked_logits")
        masked_logits = router_logits.masked_fill(
            ~sel.keep_expert.unsqueeze(0), float("-inf"))
        return BypassedTopKOutput(
            hidden_states=hidden_states,
            router_logits=masked_logits,
            topk_config=topk_mod.topk_config,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
        )
    if output_format != TopKOutputFormat.STANDARD:
        raise RuntimeError(
            "source_native TopK does not yet support output_format="
            f"{output_format!r}")
    _note_output_path(handle, "standard_masked_topk")

    topk_weights = torch.empty(
        (T, top_k), dtype=torch.float32, device=router_logits.device)
    topk_ids = torch.empty(
        (T, top_k), dtype=torch.int32, device=router_logits.device)
    handle._masked_topk_softmax_from_keep(
        router_logits,
        sel.keep_expert,
        top_k=top_k,
        topk_weights_buffer=topk_weights,
        topk_ids_buffer=topk_ids,
    )
    _debug_compare_topk(
        handle,
        topk_mod,
        router_logits=router_logits,
        top_k=top_k,
        demand_vector=(
            buffers["demand_buffer"]
            if handle.cfg.method in ("ours", "aa_fixed_b") else None),
        sel=sel,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )
    return _standard_topk_output(topk_weights, topk_ids, router_logits)
