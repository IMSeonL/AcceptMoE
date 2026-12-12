"""A small-tensor smoke of the exact pinned-CPU to GPU slot-copy source."""
import pytest
import torch

import expert_offload.slot_cache as slot_cache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_real_pinned_cpu_to_gpu_slot_copy(monkeypatch):
    device = torch.device("cuda")
    experts, capacity = 4, 2
    host_w13 = torch.empty(
        experts, 8, 4, dtype=torch.bfloat16, device="cpu", pin_memory=True
    )
    host_w2 = torch.empty(
        experts, 4, 8, dtype=torch.bfloat16, device="cpu", pin_memory=True
    )
    host_w13.copy_(torch.arange(host_w13.numel()).reshape(host_w13.shape))
    host_w2.copy_(torch.arange(host_w2.numel()).reshape(host_w2.shape))

    class Layer:
        layer_id = 0
        w13_weight = torch.nn.Parameter(
            torch.zeros(capacity, 8, 4, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        w2_weight = torch.nn.Parameter(
            torch.zeros(capacity, 4, 8, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )

    monkeypatch.setattr(
        slot_cache,
        "_CFG",
        slot_cache.OffloadConfig(
            capacity=capacity,
            load_time=True,
            stats_mode="full",
        ),
    )
    cache = slot_cache._LayerSlotCache(
        Layer(),
        capacity,
        host_weights=(host_w13, host_w2),
        gpu_memory_before=(
            torch.cuda.memory_allocated(device),
            torch.cuda.memory_reserved(device),
        ),
    )
    cache._load_masks = [7] * experts
    cache._ensure([0, 1])
    torch.cuda.synchronize(device)

    assert cache.master_device == "cpu"
    assert cache.stats.misses == 2
    assert cache.stats.bytes_h2d == 2 * cache.expert_bytes
    for expert in (0, 1):
        slot = cache._e2s_host[expert]
        assert torch.equal(cache.slot_w13[slot].cpu(), host_w13[expert])
        assert torch.equal(cache.slot_w2[slot].cpu(), host_w2[expert])
