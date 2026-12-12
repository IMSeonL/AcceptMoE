"""Native packed-MXFP4 load-time expert slots for GPT-OSS.

This module is intentionally separate from the unquantized BF16 slot cache.
It supports only SGLang 0.5.12's static GPT-OSS Mxfp4MoEMethod on SM120 with
the triton_kernels backend. Packed uint8 weights/scales remain packed on CPU
and GPU; there is no BF16 weight-dequantization fallback.
"""
from __future__ import annotations

import time
import weakref
from dataclasses import dataclass

import torch

from expert_offload import slot_cache as _slot_cache
from expert_offload.cache_state import LayerSlotState, iter_waves


PARAM_NAMES = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_bias",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_bias",
)
WEIGHT_NAMES = ("w13_weight", "w2_weight")
SCALE_NAMES = ("w13_weight_scale", "w2_weight_scale")
BIAS_NAMES = ("w13_weight_bias", "w2_weight_bias")
REPRESENTATION = "gptoss_static_mxfp4_sm120_triton_kernels"


def _reject_checkpoint_reload(*_args, **_kwargs):
    raise RuntimeError(
        "packed GPT-OSS checkpoint loader was retired after native-layout "
        "CPU masters were finalized"
    )


def _retire_weight_loaders(param_refs) -> tuple[int, int]:
    """Drop closures retaining E-sized checkpoint-layout host tensors."""
    retired = 0
    for ref in param_refs.values():
        param = ref()
        if param is not None:
            param.weight_loader = _reject_checkpoint_reload
            retired += 1
    dead = len(param_refs) - retired
    param_refs.clear()
    return retired, dead


@dataclass
class PackedStats:
    calls: int = 0
    waves: int = 0
    tokens: int = 0
    hits: int = 0
    misses: int = 0
    bytes_h2d: int = 0
    fetch_h2d_s: float = 0.0
    fetch_stall_s: float = 0.0
    active_unique: int = 0
    masked_entries: int = 0


def validate_raw_tensors(
    tensors: dict[str, torch.Tensor], *, require_cuda: bool = True
) -> tuple[int, torch.device]:
    """Validate GPT-OSS checkpoint-native packed MXFP4 tensors."""
    missing = [name for name in PARAM_NAMES if name not in tensors]
    if missing:
        raise RuntimeError(f"packed MXFP4 parameters are missing: {missing}")
    expected_dtype = {
        **{name: torch.uint8 for name in WEIGHT_NAMES + SCALE_NAMES},
        **{name: torch.bfloat16 for name in BIAS_NAMES},
    }
    bad = {
        name: str(tensors[name].dtype)
        for name, dtype in expected_dtype.items()
        if tensors[name].dtype != dtype
    }
    if bad:
        raise TypeError(
            "packed MXFP4 requires uint8 weights/scales and bf16 checkpoint "
            f"biases; got {bad}"
        )

    w13, s13, b13, w2, s2, b2 = (tensors[name] for name in PARAM_NAMES)
    expected_ndim = (3, 3, 2, 3, 3, 2)
    if any(
        tensors[name].ndim != ndim
        for name, ndim in zip(PARAM_NAMES, expected_ndim)
    ):
        raise ValueError("packed MXFP4 received unexpected tensor ranks")
    E = int(w13.shape[0])
    if E <= 0 or any(int(t.shape[0]) != E for t in tensors.values()):
        raise ValueError("packed MXFP4 requires one common positive expert axis")
    device = w13.device
    if any(t.device != device for t in tensors.values()):
        raise ValueError("packed MXFP4 tensors must share one device")
    if require_cuda and device.type != "cuda":
        raise ValueError("packed MXFP4 load-time source tensors must be CUDA")
    if not require_cuda and device.type != "cpu":
        raise ValueError("packed MXFP4 CPU masters must stay on CPU")

    two_n = int(w13.shape[1])
    packed_k = int(w13.shape[2])
    if two_n % 2:
        raise ValueError("packed MXFP4 w13 row count must be even")
    n = two_n // 2
    k = packed_k * 2
    if k % 32 or n % 32:
        raise ValueError("packed MXFP4 K and N must be divisible by 32")
    expected_shapes = {
        "w13_weight": (E, 2 * n, k // 2),
        "w13_weight_scale": (E, 2 * n, k // 32),
        "w13_weight_bias": (E, 2 * n),
        "w2_weight": (E, k, n // 2),
        "w2_weight_scale": (E, k, n // 32),
        "w2_weight_bias": (E, k),
    }
    bad_shapes = {
        name: (tuple(tensors[name].shape), shape)
        for name, shape in expected_shapes.items()
        if tuple(tensors[name].shape) != shape
    }
    if bad_shapes:
        raise ValueError(
            "packed MXFP4 tensors violate GPT-OSS shape identities: "
            f"{bad_shapes}"
        )
    return E, device


def unpack_triton_topk(topk_output, num_tokens: int):
    """Recover token-major expert ids and gate weights exactly."""
    routing_data = getattr(topk_output, "routing_data", None)
    gather = getattr(topk_output, "gather_indx", None)
    if routing_data is None or gather is None:
        raise RuntimeError(
            "packed MXFP4 offload requires TritonKernelTopKOutput"
        )
    num_experts = int(routing_data.n_expts_tot)
    top_k = int(routing_data.n_expts_act)
    if num_experts <= 0 or top_k <= 0:
        raise RuntimeError("invalid Triton routing expert counts")

    combine = gather.src_indx.to(torch.int64).reshape(-1)
    valid = combine >= 0
    route_pos = combine[valid]
    hist = routing_data.expt_hist.to(torch.int64).reshape(-1)
    if int(hist.numel()) != num_experts:
        raise RuntimeError("Triton routing histogram has the wrong size")
    sorted_ids = torch.repeat_interleave(
        torch.arange(
            num_experts, device=hist.device, dtype=torch.int64
        ),
        hist,
    )
    flat_size = int(num_tokens) * top_k
    if int(route_pos.numel()) != int(sorted_ids.numel()) or int(
        route_pos.numel()
    ) != flat_size:
        raise RuntimeError(
            "packed MXFP4 offload rejects padded/incomplete Triton routing"
        )
    if route_pos.numel():
        min_pos = int(route_pos.min().item())
        max_pos = int(route_pos.max().item())
        if (
            min_pos < 0
            or max_pos >= flat_size
            or int(torch.unique(route_pos).numel()) != flat_size
        ):
            raise RuntimeError("Triton routing permutation is not a bijection")

    gate = routing_data.gate_scal.reshape(-1)
    if int(gate.numel()) == int(combine.numel()):
        gate = gate[valid]
    elif int(gate.numel()) != int(route_pos.numel()):
        raise RuntimeError("Triton gate/permutation size mismatch")
    flat_ids = torch.full(
        (flat_size,), -1, dtype=torch.int64, device=route_pos.device
    )
    flat_weights = torch.zeros(
        (flat_size,), dtype=gate.dtype, device=gate.device
    )
    flat_ids[route_pos] = sorted_ids
    flat_weights[route_pos] = gate
    return (
        num_experts,
        flat_ids.reshape(num_tokens, top_k),
        flat_weights.reshape(num_tokens, top_k),
    )


def make_slot_topk(slot_ids, weights, capacity: int, template):
    """Rebuild slot routing metadata while retaining every original weight.

    Inactive zero-weight routes do not require their original experts. They are
    assigned deterministic, per-token unique filler slots not used by active
    routes. Their gate remains exactly zero, matching the BF16 cache semantics.
    """
    if slot_ids.ndim != 2 or weights.shape != slot_ids.shape:
        raise RuntimeError("slot routing requires matching 2-D ids/weights")
    num_tokens, top_k = slot_ids.shape
    if top_k > capacity:
        raise RuntimeError("one token routes to more experts than capacity")
    if not bool(torch.isfinite(weights).all().item()) or bool(
        (weights < 0).any().item()
    ):
        raise RuntimeError(
            "packed MXFP4 Triton routes require nonnegative finite weights"
        )

    active = weights != 0
    active_ids = torch.where(
        active, slot_ids, torch.zeros_like(slot_ids)
    )
    if bool(((active_ids < 0) & active).any().item()) or bool(
        ((active_ids >= capacity) & active).any().item()
    ):
        raise RuntimeError("active slot routing contains an out-of-range id")
    if top_k > 1:
        ordered = torch.sort(
            torch.where(active, active_ids, capacity), dim=-1
        ).values
        duplicate_active = (
            (ordered[:, 1:] == ordered[:, :-1])
            & (ordered[:, 1:] < capacity)
        )
        if bool(duplicate_active.any().item()):
            raise RuntimeError("one token contains duplicate active slot ids")

    used_counts = torch.zeros(
        (num_tokens, capacity),
        dtype=torch.int32,
        device=slot_ids.device,
    )
    used_counts.scatter_add_(1, active_ids.long(), active.to(torch.int32))
    candidates = torch.arange(
        capacity, device=slot_ids.device, dtype=torch.int64
    ).expand(num_tokens, capacity)
    free_slots = torch.sort(
        torch.where(used_counts == 0, candidates, capacity), dim=-1
    ).values[:, :top_k]
    inactive_rank = (~active).to(torch.int64).cumsum(dim=-1) - 1
    fillers = free_slots.gather(1, inactive_rank.clamp_min(0))
    filled_slot_ids = torch.where(active, active_ids, fillers)

    from sglang.srt.layers.moe.topk import routing

    pseudo_logits = torch.full(
        (num_tokens, capacity),
        -torch.inf,
        dtype=torch.float32,
        device=slot_ids.device,
    )
    ranks = torch.arange(
        top_k, 0, -1, dtype=torch.float32, device=slot_ids.device
    ).expand(num_tokens, top_k)
    pseudo_logits.scatter_(1, filled_slot_ids.long(), ranks)
    routing_data, gather, scatter = routing(
        pseudo_logits, top_k, sm_first=False
    )

    dense_weights = torch.zeros(
        (num_tokens, capacity), dtype=weights.dtype, device=weights.device
    )
    dense_weights.scatter_(1, filled_slot_ids.long(), weights)
    combine = gather.src_indx.to(torch.int64).reshape(-1)
    valid = combine >= 0
    route_pos = combine[valid]
    hist = routing_data.expt_hist.to(torch.int64).reshape(-1)
    sorted_slots = torch.repeat_interleave(
        torch.arange(capacity, device=hist.device, dtype=torch.int64), hist
    )
    if int(route_pos.numel()) != int(sorted_slots.numel()):
        raise RuntimeError("rebuilt Triton slot routing is inconsistent")
    gate = routing_data.gate_scal.reshape(-1)
    if int(gate.numel()) != int(combine.numel()):
        raise RuntimeError("rebuilt Triton routing unexpectedly padded gates")
    exact_gate = torch.zeros(
        gate.shape, dtype=weights.dtype, device=weights.device
    )
    exact_gate[valid] = dense_weights[route_pos // top_k, sorted_slots]
    routing_data.gate_scal = exact_gate.reshape_as(routing_data.gate_scal)
    return type(template)(routing_data, gather, scatter)


def _native_cpu_tensor(name: str, raw: torch.Tensor) -> torch.Tensor:
    """Match SM120 StridedLayout storage without dequantizing packed values."""
    if name in BIAS_NAMES:
        out = torch.empty(
            raw.shape, dtype=torch.float32, device="cpu", pin_memory=True
        )
        out.copy_(raw)
        return out
    shape = tuple(raw.shape[:-2]) + (raw.shape[-1], raw.shape[-2])
    out = torch.empty(shape, dtype=raw.dtype, device="cpu", pin_memory=True)
    out.copy_(raw.transpose(-2, -1))
    return out


class PackedMxfp4LayerSlotCache:
    """Per-layer native packed-MXFP4 CPU-master/GPU-slot cache."""

    weight_format = REPRESENTATION

    def __init__(
        self,
        layer,
        capacity: int,
        *,
        host_raw: dict[str, torch.Tensor],
        device: torch.device,
        gpu_memory_before,
        master_device: str = "cpu",
    ):
        if master_device not in ("cpu", "cuda"):
            raise ValueError(
                "packed MXFP4 master_device must be 'cpu' (physical offload) "
                f"or 'cuda' (transport-elided accuracy twin), got {master_device!r}"
            )
        self.E, _ = validate_raw_tensors(host_raw, require_cuda=False)
        self.X = min(int(capacity), self.E)
        if self.X <= 0:
            raise ValueError("packed MXFP4 slot capacity must be positive")
        if device.type != "cuda":
            raise ValueError("packed MXFP4 slots must be CUDA resident")
        self.master_device = master_device
        self.dev = device
        self.gpu_allocated_before, self.gpu_reserved_before = gpu_memory_before
        self._raw_host = host_raw
        self._param_refs: dict[str, weakref.ReferenceType] = {}
        self.cpu_tensors = None
        self.slot_tensors = None
        self._loaded: set[str] = set()
        self._native_ready = False
        self.expert_bytes = sum(
            tensor[0].numel()
            * (4 if name in BIAS_NAMES else tensor.element_size())
            for name, tensor in host_raw.items()
        )
        self.expert2slot = torch.full(
            (self.E,), 0, dtype=torch.long, device=self.dev
        )
        self._state = LayerSlotState(self.E, self.X)
        self._e2s_host = self._state.expert_to_slot
        self.stats = PackedStats()
        self.layer_id = int(getattr(layer, "layer_id", -1))

    def note_loaded(self, name: str) -> None:
        if name not in PARAM_NAMES:
            raise RuntimeError(f"unexpected packed MXFP4 parameter {name!r}")
        if name in self._loaded:
            raise RuntimeError(f"packed MXFP4 parameter loaded twice: {name}")
        self._loaded.add(name)

    def load_complete(self) -> bool:
        return self._loaded == set(PARAM_NAMES)

    def _check_load_complete(self) -> None:
        if not self.load_complete():
            missing = sorted(set(PARAM_NAMES) - self._loaded)
            raise RuntimeError(
                "packed MXFP4 reached forward with incomplete CPU masters; "
                f"missing={missing}"
            )

    def _finalize_native_layout(self, layer) -> None:
        if self._native_ready:
            return
        self._check_load_complete()
        method = getattr(layer, "quant_method", None)
        if (
            method is None
            or method.__class__.__name__ != "Mxfp4MoEMethod"
        ):
            raise TypeError(
                "packed MXFP4 offload requires SGLang Mxfp4MoEMethod"
            )
        if not getattr(method, "use_triton_kernels", False):
            raise RuntimeError(
                "packed MXFP4 offload requires native triton_kernels"
            )
        if getattr(method, "use_marlin", False) or getattr(
            method, "use_flashinfer", False
        ):
            raise RuntimeError(
                "packed MXFP4 offload rejects Marlin/FlashInfer layouts"
            )
        from sglang.srt.utils import is_sm120_supported

        if not is_sm120_supported():
            raise RuntimeError(
                "packed MXFP4 is certified only for SM120 StridedLayout"
            )
        runner = getattr(method, "runner", None)
        backend = getattr(runner, "runner_backend", None)
        if backend is None or not backend.is_triton_kernels():
            raise RuntimeError(
                "packed MXFP4 requires a Triton-kernels MoeRunner"
            )

        def storage_data(obj, label):
            storage = getattr(obj, "storage", None)
            data = getattr(storage, "data", None)
            if not isinstance(data, torch.Tensor):
                raise RuntimeError(
                    f"packed MXFP4 {label} is not Triton Tensor storage"
                )
            return data

        try:
            gpu = {
                "w13_weight": storage_data(
                    method.w13_weight_triton_tensor, "w13 weight"
                ),
                "w13_weight_scale": storage_data(
                    method.w13_precision_config.weight_scale, "w13 scale"
                ),
                "w13_weight_bias": layer.w13_weight_bias.data,
                "w2_weight": storage_data(
                    method.w2_weight_triton_tensor, "w2 weight"
                ),
                "w2_weight_scale": storage_data(
                    method.w2_precision_config.weight_scale, "w2 scale"
                ),
                "w2_weight_bias": layer.w2_weight_bias.data,
            }
        except AttributeError as exc:
            raise RuntimeError(
                "SGLang did not finish packed-MXFP4 post-processing"
            ) from exc

        native = {
            name: _native_cpu_tensor(name, raw)
            for name, raw in self._raw_host.items()
        }
        for name in PARAM_NAMES:
            host, slot = native[name], gpu[name]
            expected_dtype = (
                torch.float32 if name in BIAS_NAMES else torch.uint8
            )
            if (
                slot.device != self.dev
                or slot.dtype != expected_dtype
                or int(slot.shape[0]) != self.X
                or tuple(slot.shape[1:]) != tuple(host.shape[1:])
            ):
                raise RuntimeError(
                    "packed MXFP4 CPU-master/GPU-slot mismatch for "
                    f"{name}: host={tuple(host.shape)}/{host.dtype}, "
                    f"slot={tuple(slot.shape)}/{slot.dtype}"
                )
        if self.master_device == "cuda":
            # Transport-elided accuracy twin: exact-byte relocation of the
            # finished native-layout masters onto the slot device.
            native = {
                name: tensor.to(self.dev, copy=True)
                for name, tensor in native.items()
            }
        self.cpu_tensors = native
        self.slot_tensors = gpu
        # Temporary checkpoint loaders close over raw E-sized pinned tensors.
        # Retire them before clearing _raw_host, otherwise the closures retain
        # a second complete host copy beside the native-layout masters.
        (
            self.retired_weight_loaders,
            self.dead_checkpoint_parameters,
        ) = _retire_weight_loaders(self._param_refs)
        self._raw_host.clear()
        self._raw_host = None
        self.raw_checkpoint_layout_released = (
            self.retired_weight_loaders
            + self.dead_checkpoint_parameters == len(PARAM_NAMES)
            and not self._param_refs
        )
        self.expert_bytes = sum(
            tensor[0].numel() * tensor.element_size()
            for tensor in native.values()
        )
        self._native_ready = True

    def _ensure(self, need: list[int]) -> None:
        # diag guards cover ONLY the PackedStats accumulations and the CUDA-
        # event timing apparatus that feeds them, mirroring the bf16 path in
        # slot_cache._ensure: slot assignment, the packed copies, expert2slot
        # updates are identical in both stats modes. Copies stay stream-ordered
        # ahead of every consumer, so the timing synchronize is not load-bearing.
        diag = _slot_cache._CFG.stats_mode != "minimum"
        start_wall = (
            time.perf_counter()
            if (
                diag
                and self.master_device == "cpu"
                and any(self._e2s_host[expert] < 0 for expert in need)
            )
            else None
        )
        assignments = self._state.ensure(need)
        if assignments:
            if self.master_device == "cuda":
                # Transport-elided twin: batched on-device refills; H2D timers
                # stay 0 (never valid for speed/traffic claims).
                experts = torch.tensor(
                    [a.expert for a in assignments],
                    dtype=torch.long, device=self.dev,
                )
                slots = torch.tensor(
                    [a.slot for a in assignments],
                    dtype=torch.long, device=self.dev,
                )
                for name in PARAM_NAMES:
                    self.slot_tensors[name].index_copy_(
                        0, slots,
                        self.cpu_tensors[name].index_select(0, experts),
                    )
                self.expert2slot[experts] = slots
            else:
                if diag:
                    stream = torch.cuda.current_stream()
                    event_start = torch.cuda.Event(enable_timing=True)
                    event_end = torch.cuda.Event(enable_timing=True)
                    event_start.record(stream)
                for expert, slot, _ in assignments:
                    for name in PARAM_NAMES:
                        self.slot_tensors[name][slot].copy_(
                            self.cpu_tensors[name][expert], non_blocking=True
                        )
                    self.expert2slot[expert] = slot
                if diag:
                    event_end.record(stream)
                    event_end.synchronize()
                    self.stats.fetch_h2d_s += (
                        event_start.elapsed_time(event_end) / 1e3
                    )
                    self.stats.fetch_stall_s += time.perf_counter() - start_wall
            if diag:
                self.stats.misses += len(assignments)
                self.stats.bytes_h2d += len(assignments) * self.expert_bytes
        if diag:
            self.stats.hits += len(need) - len(assignments)

    def run(self, layer, hidden_states, topk_output, orig_forward):
        self._finalize_native_layout(layer)
        num_tokens = int(hidden_states.shape[0])
        num_experts, expert_ids, weights = unpack_triton_topk(
            topk_output, num_tokens
        )
        if num_experts != self.E:
            raise RuntimeError(
                f"Triton routing has E={num_experts}, expected E={self.E}"
            )
        active = weights != 0

        diag = _slot_cache._CFG.stats_mode != "minimum"
        if diag:
            self.stats.calls += 1
            self.stats.tokens += num_tokens
            self.stats.masked_entries += int((~active).sum().item())
        ids_host = expert_ids.detach().cpu().tolist()
        active_host = active.detach().cpu().tolist()
        per_token = [
            {
                int(expert)
                for expert, is_active in zip(row_ids, row_active)
                if is_active
            }
            for row_ids, row_active in zip(ids_host, active_host)
        ]
        union = set().union(*per_token) if per_token else set()
        if diag:
            self.stats.active_unique += len(union)

        def run_wave(start: int, end: int, need: list[int], wave_id: int):
            self._ensure(need)
            slot_ids = self.expert2slot[expert_ids[start:end].long()]
            slot_topk = make_slot_topk(
                slot_ids, weights[start:end], self.X, topk_output
            )
            return orig_forward(
                layer, hidden_states[start:end], slot_topk
            )

        if len(union) <= self.X:
            if diag:
                self.stats.waves += 1
            return run_wave(0, num_tokens, sorted(union), 0)

        output = None
        for wave_id, (start, end, wave_union) in enumerate(
            iter_waves(per_token, self.X)
        ):
            if diag:
                self.stats.waves += 1
            part = run_wave(start, end, wave_union, wave_id)
            if output is None:
                output = torch.empty(
                    (num_tokens,) + tuple(part.shape[1:]),
                    dtype=part.dtype,
                    device=part.device,
                )
            output[start:end] = part
        return output


def _cpu_loader(cache, name, host_param, original_loader):
    def load(
        _slot_param,
        loaded_weight,
        weight_name,
        shard_id=None,
        expert_id=None,
    ):
        if shard_id is not None or expert_id is not None:
            raise RuntimeError(
                "packed GPT-OSS loader expected one whole expert stack"
            )
        original_loader(
            host_param,
            loaded_weight,
            weight_name,
            shard_id=shard_id,
            expert_id=expert_id,
        )
        cache.note_loaded(name)

    return load


def prepare_loadtime_cache(layer, capacity: int, *, master_device: str = "cpu"):
    """Replace raw E-sized parameters with X-sized slots before weight load."""
    method = getattr(layer, "quant_method", None)
    if method is None or method.__class__.__name__ != "Mxfp4MoEMethod":
        raise TypeError("packed GPT-OSS offload requires Mxfp4MoEMethod")
    if not getattr(method, "use_triton_kernels", False):
        raise RuntimeError(
            "packed GPT-OSS offload requires --moe-runner-backend "
            "triton_kernel"
        )
    if getattr(method, "use_marlin", False) or getattr(
        method, "use_flashinfer", False
    ):
        raise RuntimeError("packed GPT-OSS offload rejects alternate layouts")
    from sglang.srt.utils import is_sm120_supported

    if not is_sm120_supported():
        raise RuntimeError("packed GPT-OSS offload supports SM120 only")
    if int(layer.moe_tp_size) != 1 or int(layer.moe_ep_size) != 1:
        raise ValueError("packed GPT-OSS offload supports TP=EP=1 only")
    if not all(hasattr(layer, name) for name in PARAM_NAMES):
        raise RuntimeError("GPT-OSS layer lacks required packed parameters")

    params = {name: getattr(layer, name) for name in PARAM_NAMES}
    raw_gpu = {name: param.data for name, param in params.items()}
    num_experts, device = validate_raw_tensors(raw_gpu)
    x = min(int(capacity), num_experts)
    if x <= 0:
        raise ValueError("packed GPT-OSS slot capacity must be positive")
    memory_before = (
        torch.cuda.memory_allocated(device),
        torch.cuda.memory_reserved(device),
    )
    host_raw = {
        name: torch.empty_like(tensor, device="cpu", pin_memory=True)
        for name, tensor in raw_gpu.items()
    }
    slots = {
        name: torch.zeros(
            (x,) + tuple(tensor.shape[1:]),
            dtype=tensor.dtype,
            device=device,
        )
        for name, tensor in raw_gpu.items()
    }
    original_loaders = {
        name: getattr(param, "weight_loader", None)
        for name, param in params.items()
    }
    missing_loaders = [
        name for name, loader in original_loaders.items() if loader is None
    ]
    if missing_loaders:
        raise RuntimeError(
            f"packed GPT-OSS parameters lack loaders: {missing_loaders}"
        )
    for name, param in params.items():
        param.data = slots[name]

    cache = PackedMxfp4LayerSlotCache(
        layer,
        capacity,
        host_raw=host_raw,
        device=device,
        gpu_memory_before=memory_before,
        master_device=master_device,
    )
    for name, param in params.items():
        host_param = torch.nn.Parameter(host_raw[name], requires_grad=False)
        param.weight_loader = _cpu_loader(
            cache, name, host_param, original_loaders[name]
        )
        cache._param_refs[name] = weakref.ref(param)

    raw_gpu.clear()
    cache.gpu_allocated_after = torch.cuda.memory_allocated(device)
    cache.gpu_reserved_after = torch.cuda.memory_reserved(device)
    cache.gpu_peak_through_conversion = torch.cuda.max_memory_allocated(device)
    return cache
