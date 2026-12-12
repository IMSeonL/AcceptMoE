"""Residency-aware pruning backed by the live slot cache or a dry-cache tracker.

Production deployment and all throughput/H2D benchmarks use ``source="slot_cache"``
backed by the physical pinned-host slot cache. ``source="shadow"`` maintains an
in-backend LRU ``LayerSlotState`` per layer with full weights kept in HBM, for
tractable full-split accuracy evaluation only (forbidden by ``run_speed.py``).
"""
from __future__ import annotations

import json
import os

import torch

from expert_offload.cache_state import LayerSlotState, iter_waves


ENV_NAME = "ACCEPTMOE_PHYSICAL_RESIDENCY"
_STATE: dict | None = None


def initialize(config) -> None:
    """Initialize residency-aware pruning from one JSON environment variable."""
    global _STATE
    raw = os.environ.get(ENV_NAME)
    if not raw:
        _STATE = None
        return
    if config.method != "ours":
        raise ValueError(f"{ENV_NAME} requires method='ours'")
    parsed = json.loads(raw)
    required = {"capacity", "max_swap", "rank", "rule", "source"}
    missing = sorted(required - parsed.keys())
    if missing:
        raise ValueError(f"{ENV_NAME} is missing required keys: {missing}")
    source = str(parsed["source"])
    if source not in ("slot_cache", "shadow"):
        raise ValueError(
            f"{ENV_NAME}.source must be 'slot_cache' or 'shadow', got {source!r}"
        )
    if parsed["rank"] not in ("demand", "count"):
        raise ValueError(f"{ENV_NAME}.rank must be 'demand' or 'count'")
    if parsed["rule"] != "mass":
        raise ValueError(f"{ENV_NAME}.rule must be 'mass'")
    capacity = int(parsed["capacity"])
    max_swap = int(parsed["max_swap"])
    if capacity <= 0 or max_swap < 0:
        raise ValueError("residency pruning requires capacity > 0 and max_swap >= 0")

    if source == "slot_cache":
        from expert_offload import slot_cache

        if int(slot_cache._CFG.capacity) != capacity:
            raise ValueError(
                f"physical residency capacity {capacity} does not match "
                f"slot-cache capacity {slot_cache._CFG.capacity}"
            )
    _STATE = {
        "capacity": capacity,
        "max_swap": max_swap,
        "rank": parsed["rank"],
        "rule": "mass",
        "source": source,
        "blocks": 0,
        "dropped": 0,
        "shadow_caches": {},
    }
    print(
        "[acceptmoe/residency] ATTACHED "
        f"capacity={capacity} max_swap={max_swap} rank={parsed['rank']} "
        f"rule=mass source={source}",
        flush=True,
    )


def active() -> bool:
    return _STATE is not None


def demand_needed() -> bool:
    return _STATE is not None and _STATE["rank"] == "demand"


def _shadow_cache(topk_mod, num_experts: int) -> LayerSlotState:
    caches: dict[int, LayerSlotState] = _STATE["shadow_caches"]
    key = id(topk_mod)
    state = caches.get(key)
    if state is None:
        state = LayerSlotState(num_experts, int(_STATE["capacity"]))
        caches[key] = state
    return state


def _resident_experts(topk_mod, num_experts: int) -> set[int]:
    if _STATE["source"] == "shadow":
        state = _shadow_cache(topk_mod, num_experts)
        return {
            expert
            for expert, slot in enumerate(state.expert_to_slot)
            if int(slot) >= 0
        }
    experts = getattr(topk_mod, "_acceptmoe_experts_ref", None)
    if experts is None:
        raise RuntimeError(
            "physical residency requires the TopK-to-FusedMoE attachment"
        )
    cache = experts.__dict__.get("_acceptmoe_slot_cache")
    if cache is None:
        return set()
    if cache is False:
        raise RuntimeError("physical slot-cache conversion was declined")
    if int(cache.X) != int(_STATE["capacity"]):
        raise RuntimeError(
            f"physical residency capacity {_STATE['capacity']} != cache X={cache.X}"
        )
    return {
        expert
        for expert, slot in enumerate(cache._e2s_host)
        if int(slot) >= 0
    }


def _advance_shadow_cache(
    topk_mod,
    router_logits: torch.Tensor,
    keep_expert: torch.Tensor,
    top_k: int,
) -> None:
    """Advance the dry-cache LRU state using the post-pruning routed waves."""
    num_experts = int(keep_expert.numel())
    state = _shadow_cache(topk_mod, num_experts)
    masked = router_logits.masked_fill(~keep_expert.unsqueeze(0), float("-inf"))
    routed_ids = torch.topk(masked, min(int(top_k), num_experts), dim=-1).indices
    token_experts = [set(row) for row in routed_ids.tolist()]
    for _lo, _hi, wave_experts in iter_waves(token_experts, state.X):
        state.ensure(wave_experts)


def apply(
    topk_mod,
    router_logits: torch.Tensor,
    keep_expert: torch.Tensor,
    top_k: int,
    *,
    demand: torch.Tensor | None,
) -> None:
    """Drop low-value nonresident experts within the paper's removal allowance."""
    if _STATE is None:
        return
    if router_logits.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("residency-aware pruning is eager-only")

    num_experts = int(keep_expert.numel())
    resident = _resident_experts(topk_mod, num_experts)
    keep_list = torch.nonzero(keep_expert, as_tuple=False).reshape(-1).tolist()
    if len(keep_list) == num_experts:
        keep_list = sorted(
            set(torch.topk(router_logits, top_k, dim=-1).indices.reshape(-1).tolist())
        )
    missing = [expert for expert in keep_list if expert not in resident]
    if _STATE["rank"] == "demand":
        if demand is None:
            raise RuntimeError("demand-ranked residency pruning lacks demand scores")
        scores = demand.detach().float().cpu()
        missing.sort(key=lambda expert: (float(scores[expert]), expert))
    else:
        ids = torch.topk(router_logits, top_k, dim=-1).indices
        counts = torch.bincount(ids.reshape(-1), minlength=num_experts)
        missing.sort(key=lambda expert: (int(counts[expert]), expert))

    ids = torch.topk(router_logits, top_k, dim=-1).indices
    counts = torch.bincount(ids.reshape(-1), minlength=num_experts)
    keep_set = set(keep_list)
    allowance = sum(
        int(counts[expert])
        for expert in torch.unique(ids).tolist()
        if expert not in keep_set
    )
    allowed_by_mass = 0
    cumulative = 0
    for expert in missing:
        cumulative += int(counts[expert])
        if cumulative > allowance:
            break
        allowed_by_mass += 1
    max_drop = min(
        int(_STATE["max_swap"]),
        max(0, len(keep_list) - int(top_k)),
        allowed_by_mass,
    )
    dropped = missing[:max_drop]
    for expert in dropped:
        keep_expert[expert] = False
    if _STATE["source"] == "shadow":
        _advance_shadow_cache(topk_mod, router_logits, keep_expert, top_k)
    _STATE["blocks"] += 1
    _STATE["dropped"] += len(dropped)
    if _STATE["blocks"] == 1:
        print(
            "[acceptmoe/residency] ENGAGED "
            f"source={_STATE['source']} missing={len(missing)} dropped={len(dropped)}",
            flush=True,
        )
