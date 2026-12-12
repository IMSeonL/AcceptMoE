"""Regression tests for selector, offload-mode, telemetry, and SGLang adapter contracts."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

import moe_budget.attach_sglang as attach_sglang
from moe_budget import physical_residency, rules
from moe_budget.config import BudgetConfig
from moe_budget.selector import (
    count_topb_keep,
    masstk_topb_keep,
    select_experts,
    uniform_shortlist,
)
from scripts.reproduction import runtime


def test_c3_resolve_budget_allows_sweep_overrides_and_validates_bounds():
    # Default resolves to paper B0
    assert runtime.resolve_budget(
        family="instruct", task="humaneval", method="acceptmoe-fixed", requested=None
    ) == 31
    # Custom budget sweep B != B0 succeeds
    assert runtime.resolve_budget(
        family="instruct", task="humaneval", method="acceptmoe-fixed", requested=27
    ) == 27
    assert runtime.resolve_budget(
        family="coder", task="humaneval", method="moespec", requested=45
    ) == 45
    # Out-of-range budgets fail closed
    for bad in (0, -5, 129):
        with pytest.raises(ValueError, match=r"must be in \[1, 128\]"):
            runtime.resolve_budget(
                family="instruct", task="humaneval", method="acceptmoe-fixed",
                requested=bad,
            )
    # Adaptive method still rejects --budget
    with pytest.raises(ValueError, match="does not accept --budget"):
        runtime.resolve_budget(
            family="instruct", task="humaneval", method="acceptmoe", requested=31
        )


def test_c1_c3_speed_path_forbids_cuda_master_and_nonpaper_kv(tmp_path):
    with pytest.raises(ValueError, match="master_device='cpu'"):
        runtime.boot_physical(
            family="gptoss", method="acceptmoe", model="m", draft="d",
            accept_rates=None, budget=None, capacity=48,
            stats_path=tmp_path / "s.json", stats_mode="minimum",
            port=31070, log_path=tmp_path / "l.log", server_python="python3",
            gpu="0", mem_fraction=0.85, kv_tokens=4096,
            master_device="cuda", strict_speed_kv=True,
        )
    with pytest.raises(ValueError, match="max-total-tokens=4096"):
        runtime.boot_physical(
            family="gptoss", method="acceptmoe", model="m", draft="d",
            accept_rates=None, budget=None, capacity=48,
            stats_path=tmp_path / "s.json", stats_mode="minimum",
            port=31070, log_path=tmp_path / "l.log", server_python="python3",
            gpu="0", mem_fraction=0.85, kv_tokens=20480,
            master_device="cpu", strict_speed_kv=True,
        )


def test_c1_shadow_and_transport_elided_configs(tmp_path):
    raw, env = runtime.physical_configuration(
        family="gptoss", method="acceptmoe",
        accept_rates=str(runtime.ROOT / "data/calibration/gptoss_tree_5_10_64.json"),
        budget=None, capacity=48, stats_path=tmp_path / "s.json",
        stats_mode="full", master_device="cuda",
    )
    assert json.loads(raw)["expert_offload"]["master_device"] == "cuda"
    assert json.loads(env["ACCEPTMOE_PHYSICAL_RESIDENCY"])["source"] == "slot_cache"

    with pytest.raises(ValueError, match="packed GPT-OSS only"):
        runtime.physical_configuration(
            family="instruct", method="acceptmoe",
            accept_rates=str(runtime.ROOT / "data/calibration/qwen3_instruct_tree_5_10_64.json"),
            budget=None, capacity=48, stats_path=tmp_path / "s.json",
            stats_mode="full", master_device="cuda",
        )

    raw_s, env_s = runtime.shadow_offload_configuration(
        family="instruct", method="acceptmoe",
        accept_rates=str(runtime.ROOT / "data/calibration/qwen3_instruct_tree_5_10_64.json"),
        budget=None, capacity=48,
    )
    assert "expert_offload" not in json.loads(raw_s)
    assert json.loads(env_s["ACCEPTMOE_PHYSICAL_RESIDENCY"])["source"] == "shadow"


def test_c1_shadow_residency_advances_lru_state(monkeypatch):
    monkeypatch.setenv(
        physical_residency.ENV_NAME,
        json.dumps({
            "capacity": 3, "max_swap": 8, "rank": "demand",
            "rule": "mass", "source": "shadow",
        }),
    )
    physical_residency.initialize(SimpleNamespace(method="ours"))
    try:
        topk_mod = SimpleNamespace()
        logits = torch.tensor([
            [9.0, 8.0, 1.0, 0.0, -1.0, -2.0],
            [0.0, 1.0, 9.0, 8.0, -1.0, -2.0],
        ])
        keep = torch.tensor([True, True, True, True, False, False])
        demand = torch.tensor([5.0, 4.0, 3.0, 2.0, 0.0, 0.0])
        physical_residency.apply(topk_mod, logits, keep, top_k=2, demand=demand)
        # Dry-cache LRU should now hold experts routed on the block (capacity=3)
        res = physical_residency._resident_experts(topk_mod, 6)
        assert 1 <= len(res) <= 3
    finally:
        physical_residency._STATE = None


def test_m1_forward_patch_dispatches_count_and_masstk_and_fails_closed():
    g = torch.Generator().manual_seed(42)
    # Construct logits where tail mass outside top-k shifts full-softmax ranking
    # away from top-k-restricted mass and vote counts.
    logits = torch.randn(16, 16, generator=g)
    logits[:, 15] = 0.8  # moderate tail mass everywhere, rarely in top-2
    b = 4
    top_k = 2
    ref_count = count_topb_keep(
        logits, top_k=top_k, b=b,
        votes_buffer=torch.zeros(16), keep_buffer=torch.zeros(16, dtype=torch.bool),
    )
    ref_masstk = masstk_topb_keep(
        logits, top_k=top_k, b=b,
        mass_buffer=torch.zeros(16), keep_buffer=torch.zeros(16, dtype=torch.bool),
        renorm=False,
    )
    ref_uniform_idx = uniform_shortlist(torch.softmax(logits, dim=-1), b)
    ref_uniform = torch.zeros(16, dtype=torch.bool)
    ref_uniform[ref_uniform_idx] = True

    def run_wrapped(method: str) -> torch.Tensor:
        captured = {}

        def orig_forward(hidden, router_logits, *args, **kwargs):
            captured["keep"] = torch.isfinite(router_logits[0])
            return router_logits

        handle = SimpleNamespace(
            cfg=BudgetConfig(method=method, uniform_b=b, mass_renorm=False),
            mode="fast",
            selector_backend="pytorch",
            triton_variant="threshold",
            topk_path="mask",
            precompute_mode="inline",
            graph_safe=False,
            telemetry=None,
            _positions=torch.zeros(16, dtype=torch.long),
            _block_n=16,
            _masked_topk_softmax_from_keep=None,
        )
        wrapped = attach_sglang._make_topk_wrapper(handle, orig_forward, top_k=top_k)
        wrapped(None, logits.clone())
        return captured["keep"]

    got_count = run_wrapped("count_topb")
    got_masstk = run_wrapped("masstk_topb")
    assert torch.equal(got_count, ref_count)
    assert torch.equal(got_masstk, ref_masstk)
    assert not torch.equal(got_masstk, ref_uniform)

    # Unknown method must fail closed, never silently run uniform
    bad_handle = SimpleNamespace(
        cfg=SimpleNamespace(method="unknown_method", uniform_b=b),
        mode="fast", selector_backend="pytorch", triton_variant="threshold",
        topk_path="mask", precompute_mode="inline", graph_safe=False,
        telemetry=None,
        _positions=torch.zeros(16, dtype=torch.long),
        _block_n=16,
        _masked_topk_softmax_from_keep=None,
    )
    wrapped_bad = attach_sglang._make_topk_wrapper(
        bad_handle, lambda h, r, *a, **kw: r, top_k=top_k
    )
    with pytest.raises(ValueError, match="unsupported moe_budget method"):
        wrapped_bad(None, logits.clone())


def test_m2_selector_enforces_min_k_when_unanchored_and_zero_residual():
    probs = torch.softmax(torch.randn(8, 16), dim=-1)
    # Zero acceptance weights at depths 1,2 with anchor_depths=(0,) -> |A|=0 and residual=0
    res = select_experts(
        probs,
        torch.tensor([1, 1, 1, 1, 2, 2, 2, 2]),
        accept_rates={0: 1.0, 1: 0.0, 2: 0.0, "default": 0.0},
        beta=0.5,
        k=4,
        target_tau=0.7,
        auto_b_rule="effective_rank",
        anchor_depths=(0,),
        normalize_mode="dn_sqrt",
        demand_score_mode="topk_softmax",
    )
    assert res.shortlist.numel() == 4
    assert int(res.n_residual.item()) == 4


def test_m2_rules_effective_rank_clamps_negative_inputs():
    n = rules.effective_rank(torch.tensor([1.0, 1.0, -0.5, 0.0]))
    assert torch.isfinite(n.float())
    assert int(n.item()) >= 1
