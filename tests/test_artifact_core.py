import json
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest
import torch

import expert_offload.slot_cache as slot_cache
from expert_offload.cache_state import LayerSlotState, SlotAssignment, iter_waves
from expert_offload.gptoss_packed import validate_raw_tensors
from expert_offload.slot_cache import offload_config_from_server_args
from moe_budget.config import BudgetConfig
from moe_budget.selector import masstk_topb_keep, select_experts
from scripts.reproduction import check_reported, runtime


ROOT = Path(__file__).resolve().parents[1]


def test_effective_rank_selector_preserves_anchor_and_native_topk():
    logits = torch.tensor([
        [8.0, 7.0, 1.0, 0.0, -1.0],
        [0.0, 1.0, 7.0, 6.0, -1.0],
        [0.0, 1.0, 2.0, 7.0, 6.0],
    ])
    probabilities = torch.softmax(logits, dim=-1)
    result = select_experts(
        probabilities,
        torch.tensor([0, 1, 2]),
        accept_rates={0: 1.0, 1: 0.4, 2: 0.2, "default": 0.2},
        beta=0.5,
        k=2,
        target_tau=0.7,
        auto_b_rule="effective_rank",
        anchor_depths=(0,),
        normalize_mode="dn_sqrt",
        demand_score_mode="topk_softmax",
    )
    anchor = set(torch.topk(probabilities[0], 2).indices.tolist())
    assert anchor <= set(result.shortlist.tolist())
    assert len(result.shortlist) >= 2


def test_paper_config_rejects_nonpaper_method():
    with pytest.raises(ValueError, match="method must be"):
        BudgetConfig(method="random_topb")


def test_moespec_topk_mass_stays_inside_natural_union_when_budget_fits():
    generator = torch.Generator().manual_seed(7)
    logits = torch.randn(24, 32, generator=generator)
    natural = set(torch.topk(logits, 4, dim=-1).indices.flatten().tolist())
    mass = torch.zeros(32)
    keep = torch.zeros(32, dtype=torch.bool)
    selected = masstk_topb_keep(
        logits,
        top_k=4,
        b=8,
        mass_buffer=mass,
        keep_buffer=keep,
        renorm=False,
    )
    assert int(selected.sum()) == 8
    assert set(torch.nonzero(selected).flatten().tolist()) <= natural


def test_lru_and_multiwave_contract():
    state = LayerSlotState(num_experts=6, capacity=3)
    assert state.ensure([0, 1]) == [
        SlotAssignment(0, 2, -1),
        SlotAssignment(1, 1, -1),
    ]
    assert state.ensure([1, 2]) == [SlotAssignment(2, 0, -1)]
    assert list(iter_waves([{0, 1}, {1, 2}, {3}, {2, 3}], 3)) == [
        (0, 2, [0, 1, 2]),
        (2, 4, [2, 3]),
    ]


def test_offload_config_master_device_and_forbidden_keys():
    base = {
        "capacity": 48,
        "load_time": True,
        "expected_layers": 48,
    }
    config_default = offload_config_from_server_args(SimpleNamespace(
        json_model_override_args=json.dumps({"expert_offload": base})
    ))
    assert config_default.capacity == 48 and config_default.master_device == "cpu"
    config_cuda = offload_config_from_server_args(SimpleNamespace(
        json_model_override_args=json.dumps(
            {"expert_offload": dict(base, master_device="cuda")}
        )
    ))
    assert config_cuda.master_device == "cuda"
    with pytest.raises(ValueError, match="requires load_time"):
        offload_config_from_server_args(SimpleNamespace(
            json_model_override_args=json.dumps({
                "expert_offload": {"capacity": 48, "master_device": "cuda"}
            })
        ))
    with pytest.raises(ValueError, match="master_device"):
        offload_config_from_server_args(SimpleNamespace(
            json_model_override_args=json.dumps(
                {"expert_offload": dict(base, master_device="nvme")}
            )
        ))
    for key in ("replay_path", "replay_metadata"):
        invalid = dict(base, **{key: "forbidden"})
        with pytest.raises(ValueError, match="forbidden"):
            offload_config_from_server_args(SimpleNamespace(
                json_model_override_args=json.dumps({
                    "expert_offload": invalid
                })
            ))


def test_physical_override_has_only_cpu_master(tmp_path):
    raw, environment = runtime.physical_configuration(
        family="gptoss",
        method="acceptmoe",
        accept_rates=str(ROOT / "data/calibration/gptoss_tree_5_10_64.json"),
        budget=None,
        capacity=48,
        stats_path=tmp_path / "stats.json",
        stats_mode="full",
    )
    parsed = json.loads(raw)
    physical = parsed["expert_offload"]
    assert physical["master_device"] == "cpu"
    assert physical["load_time"] is True
    assert physical["snapshot_control"] is True
    assert "replay_path" not in physical
    residency = json.loads(environment["ACCEPTMOE_PHYSICAL_RESIDENCY"])
    assert residency["source"] == "slot_cache"


@pytest.mark.skipif(
    not hasattr(socket, "SO_PEERCRED"),
    reason="Linux SO_PEERCRED required",
)
def test_authenticated_snapshot_client_advances_exact_dump(tmp_path, monkeypatch):
    class FakeCache:
        def __init__(self):
            self.stats = slot_cache._Stats()
            self.dev = "cpu"
            self.E = 8
            self.X = 2
            self.expert_bytes = 128
            self.gpu_allocated_before = 0
            self.gpu_reserved_before = 0
            self.gpu_allocated_after = 0
            self.gpu_reserved_after = 0
            self.gpu_peak_through_conversion = 0

        def load_complete(self):
            return True

    stats_path = tmp_path / "stats.json"
    slot_cache._stop_snapshot_control()
    monkeypatch.setattr(
        slot_cache,
        "_CFG",
        slot_cache.OffloadConfig(
            capacity=2,
            load_time=True,
            expected_layers=1,
            stats_path=str(stats_path),
            snapshot_control=True,
        ),
    )
    monkeypatch.setattr(slot_cache, "_CACHES", [FakeCache()])
    monkeypatch.setattr(slot_cache, "_DUMP_SEQ", 0)
    monkeypatch.setattr(slot_cache.torch.cuda, "memory_allocated", lambda *_: 0)
    monkeypatch.setattr(slot_cache.torch.cuda, "memory_reserved", lambda *_: 0)
    monkeypatch.setattr(
        slot_cache.torch.cuda, "max_memory_allocated", lambda *_: 0
    )
    try:
        slot_cache._start_snapshot_control()
        slot_cache.dump_stats()
        initial = runtime.read_json(stats_path)
        final = runtime.request_control_snapshot(stats_path, initial)
        assert initial["dump_seq"] == 1
        assert final["dump_seq"] == 2
        assert final["scheduler_pid"] == initial["scheduler_pid"]
    finally:
        slot_cache._stop_snapshot_control()


def test_native_packed_mxfp4_layout_is_not_dequantized():
    tensors = {
        "w13_weight": torch.zeros(3, 128, 32, dtype=torch.uint8),
        "w13_weight_scale": torch.zeros(3, 128, 2, dtype=torch.uint8),
        "w13_weight_bias": torch.zeros(3, 128, dtype=torch.bfloat16),
        "w2_weight": torch.zeros(3, 64, 32, dtype=torch.uint8),
        "w2_weight_scale": torch.zeros(3, 64, 2, dtype=torch.uint8),
        "w2_weight_bias": torch.zeros(3, 64, dtype=torch.bfloat16),
    }
    experts, device = validate_raw_tensors(tensors, require_cuda=False)
    assert experts == 3 and device.type == "cpu"


@pytest.mark.parametrize(
    "path",
    [
        "data/prompts/qwen_speed_prompts.json",
        "data/prompts/gptoss_speed_prompts.json",
    ],
)
def test_all_frozen_prompt_hashes(path):
    for task in ("gsm8k", "math500", "humaneval", "mbpp"):
        prompts, warmup = runtime.load_frozen_prompts(ROOT / path, task)
        assert len(prompts) == 50
        assert warmup["index"] == 50


def test_frozen_gptoss_harmony_template_hash():
    template = (
        ROOT / "data/protocol/gptoss_harmony_template_20260724.jinja"
    )
    assert runtime.sha256_bytes(template.read_bytes()) == (
        "61ddb333559ffd2418642adf4962aef22c5ac34f8544cc291f4c5b723529dadd"
    )


def test_bundled_data_recomputes_paper_headlines():
    assert check_reported.compute()["all_paper_headlines_match"] is True


def test_hardware_gate_paper_certification_and_nonpaper_replication():
    nonpaper = {
        "available": True,
        "name": "NVIDIA H100 80GB HBM3",
        "memory_mib": 81_000,
        "compute_capability": "9.0",
    }
    # Default mode allows any available CUDA GPU while stamping paper_hardware_match=False.
    default_relaxed = runtime.hardware_gate(nonpaper, storage="hbm", formal=True)
    assert default_relaxed["pass"] and not default_relaxed["paper_hardware_match"]
    assert default_relaxed["formal_requires_match"] is False
    # Strict paper-hardware mode fails closed on non-paper GPUs.
    strict = runtime.hardware_gate(
        nonpaper, storage="hbm", formal=True, strict_hardware=True
    )
    assert not strict["pass"] and not strict["paper_hardware_match"]
    assert strict["formal_requires_match"] is True
    strict_compat = runtime.hardware_gate(
        nonpaper, storage="hbm", formal=True, allow_nonpaper=False
    )
    assert not strict_compat["pass"] and not strict_compat["paper_hardware_match"]
    paper = {
        "available": True,
        "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "memory_mib": 97_887,
        "compute_capability": "12.0",
    }
    certified = runtime.hardware_gate(
        paper, storage="hbm", formal=True, strict_hardware=True
    )
    assert certified["pass"] and certified["paper_hardware_match"]
    smoke = runtime.hardware_gate(
        nonpaper, storage="offload", formal=False, strict_hardware=True
    )
    assert smoke["pass"] and not smoke["paper_hardware_match"]
