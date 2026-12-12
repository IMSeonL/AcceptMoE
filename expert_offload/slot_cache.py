"""Expert-granular CPU offload for sglang FusedMoE via runtime attach (v0).

Checkpoint expert shards are redirected into pinned CPU masters during model
load, so all expert stacks are never simultaneously resident on GPU. Every forward
ensures the experts routed by topk_ids are
resident (synchronous H2D fetch into LRU slots, timed), remaps
topk_ids -> slot ids and calls the stock forward. When one call's
unique-expert union exceeds X, tokens are greedily packed into waves whose
union fits; each token runs exactly once with all its experts. The routing,
placement, and cache-transition semantics are exact.

Composition with moe_budget: experts masked by the budget filter appear in
topk_ids with weight exactly 0 (-inf logit mask). They are EXCLUDED from
the residency need-set (no fetch) and remapped to slot 0, preserving the zeroed
contribution while realizing the fetch savings.

Eager only: launch with --disable-cuda-graph --disable-piecewise-cuda-graph.
Config rides --json-model-override-args
  '{"expert_offload": {"capacity": 64, "stats_path": "/tmp/eo.json"}}'
(spawn-safe: children re-read server_args). This module's
run_scheduler_process installs the FusedMoE class patch, then delegates to
moe_budget.attach_sglang.run_scheduler_process so filter and cache compose.
"""
from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import os
import tempfile
import secrets
import signal
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Optional

import torch
from expert_offload.cache_state import LayerSlotState, iter_waves


@dataclass
class OffloadConfig:
    capacity: int = 0            # GPU slots per layer; 0 = disabled
    stats_path: Optional[str] = None
    dump_every: int = 512        # dump stats every N managed forwards
    # 'full' = per-call diagnostic counters + periodic modulo dumps.
    # 'minimum' = skip the pure-diagnostic hot-path counter/timing updates
    # (timing cells); boot and configured on-demand dumps remain available.
    stats_mode: str = "full"
    # RTX 5090 Qwen runner only; shared offload users retain legacy
    # SIGUSR1/dump behavior unless they explicitly opt in to the authenticated
    # scheduler-owned socket.
    snapshot_control: bool = False
    expected_layers: Optional[int] = None  # engagement gate in drivers
    load_time: bool = False      # prepare CPU masters during model construction
    master_device: str = "cpu"   # 'cpu' (physical) or 'cuda' (packed accuracy twin)


_CFG = OffloadConfig()
_ORIG_FORWARD = None
_ORIG_INIT = None
_CACHES: list[object] = []
_CALLS = 0
_DUMP_SEQ = 0  # diagnostic: dump_stats() invocations that actually wrote
_DUMP_LOCK = threading.Lock()
_SNAPSHOT_CONTROL: dict | None = None
_SNAPSHOT_CONTROL_MAX_REQUEST_BYTES = 4096
_SNAPSHOT_CONTROL_IO_TIMEOUT_S = 120.0


@dataclass
class _Stats:
    calls: int = 0
    waves: int = 0
    tokens: int = 0
    hits: int = 0
    misses: int = 0
    bytes_h2d: int = 0
    # fetch_h2d_s: GPU-side copy duration (CUDA events around the copies,
    # excludes draining previously queued kernels). fetch_stall_s: host wall
    # inside _ensure incl. the queue drain - an upper bound, NOT pure H2D.
    fetch_h2d_s: float = 0.0
    fetch_stall_s: float = 0.0
    active_unique: int = 0       # sum of per-call active unique experts
    masked_entries: int = 0      # weight-0 (budget-filtered) topk entries


def _validate_expert_tensors(w13, w2, *, require_cuda: bool = True) -> None:
    """Fail closed outside the only configuration certified by v0."""
    if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise TypeError(
            "expert_offload v0 supports bf16 expert weights only; "
            f"got w13={w13.dtype}, w2={w2.dtype}. Quantized/fp16 "
            "weights require a scale-aware slot implementation.")
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError(
            "expert_offload requires stacked 3-D w13/w2 tensors; "
            f"got shapes {tuple(w13.shape)} and {tuple(w2.shape)}")
    if int(w13.shape[0]) <= 0 or w13.shape[0] != w2.shape[0]:
        raise ValueError(
            "expert_offload requires the same positive expert dimension "
            "for w13 and w2")
    if w13.device != w2.device:
        raise ValueError("expert_offload requires w13 and w2 on one device")
    if require_cuda and not w13.is_cuda:
        raise ValueError("expert_offload requires GPU-resident source weights")


class _LayerSlotCache:
    """Per-FusedMoE-instance slot cache. All host bookkeeping is python-side
    (bs=1 latency regime; a few hundred entries per step)."""

    def __init__(self, layer, capacity: int, *, host_weights=None,
                 gpu_memory_before=None):
        if host_weights is None:
            w13 = layer.w13_weight.data
            w2 = layer.w2_weight.data
            _validate_expert_tensors(w13, w2)
            self.E = int(w13.shape[0])
            self.X = int(min(capacity, self.E))
            self.dev = w13.device
            self.gpu_allocated_before = torch.cuda.memory_allocated(self.dev)
            self.gpu_reserved_before = torch.cuda.memory_reserved(self.dev)
            expert_w13, expert_w2 = w13, w2
        else:
            cpu_w13, cpu_w2 = host_weights
            slot_w13 = layer.w13_weight.data
            slot_w2 = layer.w2_weight.data
            _validate_expert_tensors(cpu_w13, cpu_w2, require_cuda=False)
            _validate_expert_tensors(slot_w13, slot_w2)
            self.E = int(cpu_w13.shape[0])
            self.X = int(slot_w13.shape[0])
            self.dev = slot_w13.device
            if self.X != min(int(capacity), self.E):
                raise ValueError("load-time slot capacity does not match config")
            if (slot_w13.shape[1:] != cpu_w13.shape[1:]
                    or slot_w2.shape[1:] != cpu_w2.shape[1:]):
                raise ValueError("load-time CPU masters and GPU slots disagree")
            if gpu_memory_before is None:
                raise ValueError("load-time cache requires GPU memory baseline")
            self.gpu_allocated_before, self.gpu_reserved_before = (
                gpu_memory_before)
            expert_w13, expert_w2 = cpu_w13, cpu_w2
        self.expert_bytes = (
            expert_w13[0].numel() * expert_w13.element_size()
            + expert_w2[0].numel() * expert_w2.element_size())
        self.master_device = "cpu"

        if host_weights is None:
            self.cpu_w13 = torch.empty_like(
                w13, device="cpu", pin_memory=True)
            self.cpu_w13.copy_(w13)
            self.cpu_w2 = torch.empty_like(
                w2, device="cpu", pin_memory=True)
            self.cpu_w2.copy_(w2)

            # zeros, not empty: masked entries may remap to slot 0 before fill.
            slot_w13 = torch.zeros((self.X,) + tuple(w13.shape[1:]),
                                   dtype=w13.dtype, device=self.dev)
            slot_w2 = torch.zeros((self.X,) + tuple(w2.shape[1:]),
                                  dtype=w2.dtype, device=self.dev)
            layer.w13_weight.data = slot_w13
            layer.w2_weight.data = slot_w2
        else:
            self.cpu_w13, self.cpu_w2 = cpu_w13, cpu_w2
        self.slot_w13 = slot_w13
        self.slot_w2 = slot_w2

        self.expert2slot = torch.full((self.E,), 0, dtype=torch.long,
                                      device=self.dev)
        self._state = LayerSlotState(self.E, self.X)
        self._e2s_host = self._state.expert_to_slot
        self.stats = _Stats()
        self._load_masks = [0] * self.E if host_weights is not None else None
        self._load_checked = host_weights is None
        self.layer_id = int(getattr(layer, "layer_id", -1))


    def note_loaded(self, expert_id: int, shard_id: str) -> None:
        bits = {"w1": 1, "w3": 2, "w2": 4}
        if self._load_masks is None or shard_id not in bits:
            raise RuntimeError(f"unexpected load-time expert shard {shard_id!r}")
        expert_id = int(expert_id)
        if expert_id < 0 or expert_id >= self.E:
            raise RuntimeError(f"expert id {expert_id} is out of range")
        self._load_masks[expert_id] |= bits[shard_id]

    def _check_load_complete(self) -> None:
        if self._load_checked:
            return
        missing = [
            expert for expert, mask in enumerate(self._load_masks)
            if mask != 7
        ]
        if missing:
            raise RuntimeError(
                "load-time expert offload reached forward with incomplete "
                f"CPU masters; missing experts={missing[:8]}")
        self._load_checked = True

    def load_complete(self) -> bool:
        return (
            self._load_masks is None
            or all(mask == 7 for mask in self._load_masks)
        )

    # ---------------- residency ----------------
    def _ensure(self, need: list[int]) -> None:
        """Fetch missing experts among `need` (must fit in X)."""
        # diag guards cover ONLY the _Stats accumulations and the CUDA-event
        # timing apparatus that exists to feed them; slot assignment, the
        # weight copies and expert2slot updates are identical in both stats
        # modes (copies stay stream-ordered ahead of
        # every consumer, so the timing synchronize is not load-bearing).
        diag = _CFG.stats_mode != "minimum"
        if diag:
            misses = [e for e in need if self._e2s_host[e] < 0]
            t0 = time.perf_counter() if misses else None
        assignments = self._state.ensure(need)
        if assignments:
            if diag:
                stream = torch.cuda.current_stream()
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record(stream)
            for expert, slot, _ in assignments:
                self.slot_w13[slot].copy_(
                    self.cpu_w13[expert], non_blocking=True)
                self.slot_w2[slot].copy_(
                    self.cpu_w2[expert], non_blocking=True)
                self.expert2slot[expert] = slot
            if diag:
                ev_end.record(stream)
                ev_end.synchronize()
                self.stats.fetch_h2d_s += ev_start.elapsed_time(ev_end) / 1e3
                self.stats.fetch_stall_s += time.perf_counter() - t0
                self.stats.misses += len(assignments)
                self.stats.bytes_h2d += len(assignments) * self.expert_bytes
        if diag:
            self.stats.hits += len(need) - len(assignments)

    # ---------------- forward ----------------
    def run(self, layer, hidden_states, topk_output, orig_forward):
        self._check_load_complete()
        if len(topk_output) != 3:
            raise RuntimeError(
                "expert_offload: only 3-field StandardTopKOutput is "
                f"supported, got {type(topk_output).__name__} with "
                f"{len(topk_output)} fields (Packed/bypassed formats need "
                "explicit support)")
        tw, ti, rl = topk_output[0], topk_output[1], topk_output[2]
        st = self.stats
        diag = _CFG.stats_mode != "minimum"
        if diag:
            st.calls += 1
            st.tokens += int(ti.shape[0])
        active = tw != 0
        if diag:
            st.masked_entries += int((~active).sum().item())
        ti_host = ti.cpu().tolist()
        act_host = active.cpu().tolist()

        per_token: list[set[int]] = []
        for row_ids, row_act in zip(ti_host, act_host):
            per_token.append({int(e) for e, a in zip(row_ids, row_act) if a})
        union: set[int] = set().union(*per_token) if per_token else set()
        if diag:
            st.active_unique += len(union)

        make = type(topk_output)

        if len(union) <= self.X:
            if diag:
                st.waves += 1
            self._ensure(sorted(union))
            remapped = self.expert2slot[ti.long()]
            remapped = torch.where(active, remapped,
                                   torch.zeros_like(remapped))
            return orig_forward(
                layer, hidden_states,
                make(tw, remapped.to(ti.dtype), rl))

        T = ti.shape[0]
        out = None
        for wave_id, (start, end, wave_union) in enumerate(
                iter_waves(per_token, self.X)):
            if diag:
                st.waves += 1
            self._ensure(wave_union)
            sl = slice(start, end)
            remapped = self.expert2slot[ti[sl].long()]
            remapped = torch.where(active[sl], remapped,
                                   torch.zeros_like(remapped))
            part = orig_forward(
                layer, hidden_states[sl],
                make(tw[sl], remapped.to(ti.dtype), rl[sl]))
            if out is None:
                out = torch.empty((T,) + tuple(part.shape[1:]),
                                  dtype=part.dtype, device=part.device)
            out[sl] = part
        return out


# ------------------------- class patch -------------------------
def _patched_forward(self, hidden_states, topk_output):
    global _CALLS
    sc = self.__dict__.get("_acceptmoe_slot_cache")
    if sc is None:
        sc = _try_convert(self)
        self.__dict__["_acceptmoe_slot_cache"] = sc if sc else False
    if sc:
        out = sc.run(self, hidden_states, topk_output, _ORIG_FORWARD)
        _CALLS += 1
        if _CALLS == 1 and _CFG.stats_path:
            # Boot dump publishes scheduler identity and, when explicitly
            # enabled, the control endpoint used for later RTX snapshots.
            dump_stats()
        if (_CFG.stats_mode != "minimum"
                and _CFG.stats_path and _CALLS % _CFG.dump_every == 0):
            dump_stats()
        return out
    return _ORIG_FORWARD(self, hidden_states, topk_output)


def _cpu_weight_loader(cache, host_param, original_loader):
    """Redirect one unquantized expert Parameter's checkpoint shards to CPU."""
    def load(_slot_param, loaded_weight, weight_name, shard_id, expert_id):
        original_loader(
            host_param, loaded_weight, weight_name,
            shard_id=shard_id, expert_id=expert_id)
        cache.note_loaded(expert_id, shard_id)
    return load


def _prepare_loadtime_cache(layer) -> None:
    if _CFG.capacity <= 0:
        return
    if layer.quant_method.__class__.__name__ == "Mxfp4MoEMethod":
        from expert_offload.gptoss_packed import prepare_loadtime_cache

        cache = prepare_loadtime_cache(
            layer, _CFG.capacity, master_device=_CFG.master_device
        )
        _CACHES.append(cache)
        layer.__dict__["_acceptmoe_slot_cache"] = cache
        print(
            "[expert_offload] load-time converted packed MXFP4 layer "
            f"E={cache.E} X={cache.X} "
            f"master_device={cache.master_device} "
            f"({len(_CACHES)} layers so far)",
            flush=True,
        )
        return
    if _CFG.master_device != "cpu":
        raise ValueError(
            "BF16 load-time expert offload supports master_device='cpu' only"
        )
    if layer.quant_method.__class__.__name__ != "UnquantizedFusedMoEMethod":
        raise TypeError("load-time expert offload supports unquantized bf16 only")
    if int(layer.moe_tp_size) != 1 or int(layer.moe_ep_size) != 1:
        raise ValueError("load-time expert offload supports TP=EP=1 only")
    if hasattr(layer, "w13_weight_bias") or hasattr(layer, "w2_weight_bias"):
        raise ValueError("load-time expert offload does not support expert bias")

    p13, p2 = layer.w13_weight, layer.w2_weight
    full_w13, full_w2 = p13.data, p2.data
    _validate_expert_tensors(full_w13, full_w2)
    dev = full_w13.device
    memory_before = (
        torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev))
    cpu_w13 = torch.empty_like(full_w13, device="cpu", pin_memory=True)
    cpu_w2 = torch.empty_like(full_w2, device="cpu", pin_memory=True)
    x = min(int(_CFG.capacity), int(full_w13.shape[0]))
    slot_w13 = torch.zeros(
        (x,) + tuple(full_w13.shape[1:]), dtype=full_w13.dtype, device=dev)
    slot_w2 = torch.zeros(
        (x,) + tuple(full_w2.shape[1:]), dtype=full_w2.dtype, device=dev)
    original_w13_loader = p13.weight_loader
    original_w2_loader = p2.weight_loader
    p13.data = slot_w13
    p2.data = slot_w2
    del full_w13, full_w2

    cache = _LayerSlotCache(
        layer, _CFG.capacity, host_weights=(cpu_w13, cpu_w2),
        gpu_memory_before=memory_before)
    host_p13 = torch.nn.Parameter(cpu_w13, requires_grad=False)
    host_p2 = torch.nn.Parameter(cpu_w2, requires_grad=False)
    p13.weight_loader = _cpu_weight_loader(
        cache, host_p13, original_w13_loader)
    p2.weight_loader = _cpu_weight_loader(
        cache, host_p2, original_w2_loader)
    cache.gpu_allocated_after = torch.cuda.memory_allocated(dev)
    cache.gpu_reserved_after = torch.cuda.memory_reserved(dev)
    cache.gpu_peak_through_conversion = torch.cuda.max_memory_allocated(dev)
    _CACHES.append(cache)
    layer.__dict__["_acceptmoe_slot_cache"] = cache
    print(f"[expert_offload] load-time converted layer E={cache.E} "
          f"X={cache.X} ({len(_CACHES)} layers so far)", flush=True)


def _patched_init(self, *args, **kwargs):
    _ORIG_INIT(self, *args, **kwargs)
    _prepare_loadtime_cache(self)


def _try_convert(layer):
    if _CFG.capacity <= 0:
        return None
    if layer.quant_method.__class__.__name__ == "Mxfp4MoEMethod":
        raise RuntimeError(
            "packed GPT-OSS MXFP4 offload requires load_time=true")
    if not (hasattr(layer, "w13_weight") and hasattr(layer, "w2_weight")):
        raise RuntimeError(
            "expert_offload patched FusedMoE but found no stacked "
            "w13_weight/w2_weight; this backend is unsupported")
    cache = _LayerSlotCache(layer, _CFG.capacity)
    cache.gpu_allocated_after = torch.cuda.memory_allocated(cache.dev)
    cache.gpu_reserved_after = torch.cuda.memory_reserved(cache.dev)
    cache.gpu_peak_through_conversion = torch.cuda.max_memory_allocated(
        cache.dev)
    _CACHES.append(cache)
    print(f"[expert_offload] converted layer E={cache.E} X={cache.X} "
          f"({len(_CACHES)} layers so far)", flush=True)
    return cache


def _sigusr1_dump_handler(signum, frame) -> None:
    """Legacy on-demand snapshot for non-RTX shared offload consumers."""
    dump_stats()


def _install_signal_handler() -> None:
    try:
        signal.signal(signal.SIGUSR1, _sigusr1_dump_handler)
    except ValueError:
        # signal.signal only works on the main thread of the main
        # interpreter; degrade to atexit/modulo/boot dumps.
        print(
            "[expert_offload] could not install SIGUSR1 stats handler "
            "(not on main thread); on-demand snapshots unavailable",
            flush=True,
        )


def _recv_control_request(conn: socket.socket) -> dict:
    """Read one bounded newline-delimited JSON control request."""
    chunks: list[bytes] = []
    total = 0
    while True:
        remaining = _SNAPSHOT_CONTROL_MAX_REQUEST_BYTES + 1 - total
        chunk = conn.recv(min(1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > _SNAPSHOT_CONTROL_MAX_REQUEST_BYTES:
            raise ValueError("snapshot control request exceeds size limit")
        if b"\n" in chunk:
            break
    raw = b"".join(chunks)
    if b"\n" not in raw:
        raise ValueError("snapshot control request lacks newline terminator")
    raw, trailing = raw.split(b"\n", 1)
    if trailing:
        raise ValueError("snapshot control accepts exactly one request")
    request = json.loads(raw)
    if not isinstance(request, dict):
        raise ValueError("snapshot control request must be a JSON object")
    return request


def _send_control_message(conn: socket.socket, payload: dict) -> None:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8") + b"\n"
    conn.sendall(raw)


def _snapshot_control_peer_uid(conn: socket.socket) -> int:
    if not hasattr(socket, "SO_PEERCRED"):
        raise RuntimeError("snapshot control requires Linux SO_PEERCRED")
    raw = conn.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
    )
    _pid, uid, _gid = struct.unpack("3i", raw)
    return uid


def _snapshot_control_loop(listener: socket.socket, token: str) -> None:
    """Blocking scheduler-side control service; no polling hits hot paths."""
    while True:
        try:
            conn, _addr = listener.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(_SNAPSHOT_CONTROL_IO_TIMEOUT_S)
            try:
                if _snapshot_control_peer_uid(conn) != os.getuid():
                    raise PermissionError("snapshot control peer UID mismatch")
                request = _recv_control_request(conn)
                if request.get("schema") != 1:
                    raise ValueError("snapshot control schema mismatch")
                if not secrets.compare_digest(
                        str(request.get("token", "")), token):
                    raise PermissionError("snapshot control token mismatch")
                command = request.get("command")
                if command == "stop":
                    _send_control_message(
                        conn, {"schema": 1, "ok": True}
                    )
                    return
                if command != "snapshot":
                    raise ValueError("unsupported snapshot control command")
                with _DUMP_LOCK:
                    written = _dump_stats_locked()
                if written is None:
                    raise RuntimeError("slot-cache stats are not ready")
                payload, raw_sha256 = written
                _send_control_message(conn, {
                    "schema": 1,
                    "ok": True,
                    "scheduler_pid": payload["scheduler_pid"],
                    "dump_seq": payload["dump_seq"],
                    "dump_unix_time": payload["dump_unix_time"],
                    "stats_mode": payload["stats_mode"],
                    "stats_sha256": raw_sha256,
                })
            except BaseException as exc:
                with contextlib.suppress(BaseException):
                    _send_control_message(conn, {
                        "schema": 1,
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    })


def _start_snapshot_control() -> dict:
    """Start one authenticated abstract-AF_UNIX service in the scheduler."""
    global _SNAPSHOT_CONTROL
    if _SNAPSHOT_CONTROL is not None:
        if _SNAPSHOT_CONTROL["thread"].is_alive():
            return _SNAPSHOT_CONTROL["metadata"]
        raise RuntimeError(
            "stale expert_offload snapshot control state is not reusable"
        )
    if not hasattr(socket, "AF_UNIX") or not hasattr(socket, "SO_PEERCRED"):
        raise RuntimeError(
            "expert_offload snapshot control requires Linux AF_UNIX/SO_PEERCRED"
        )
    token = secrets.token_hex(32)
    address = f"\0acceptmoe-slot-{os.getpid()}-{token[:16]}"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(address)
        listener.listen(4)
    except BaseException:
        listener.close()
        raise
    metadata = {
        "schema": 1,
        "transport": "unix_abstract",
        "address": address,
        "token": token,
        "scheduler_pid": os.getpid(),
    }
    thread = threading.Thread(
        target=_snapshot_control_loop,
        args=(listener, token),
        name="acceptmoe-slot-snapshot-control",
        daemon=True,
    )
    _SNAPSHOT_CONTROL = {
        "listener": listener,
        "thread": thread,
        "metadata": metadata,
    }
    thread.start()
    return metadata


def _stop_snapshot_control() -> None:
    """Best-effort shutdown used by clean interpreter exit and CPU tests."""
    global _SNAPSHOT_CONTROL
    state = _SNAPSHOT_CONTROL
    if state is None:
        return
    metadata = state["metadata"]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(1.0)
            conn.connect(metadata["address"])
            _send_control_message(conn, {
                "schema": 1,
                "command": "stop",
                "token": metadata["token"],
            })
            with contextlib.suppress(BaseException):
                conn.recv(4096)
    except BaseException:
        pass
    with contextlib.suppress(BaseException):
        state["listener"].close()
    state["thread"].join(timeout=2.0)
    if state["thread"].is_alive():
        print(
            "[expert_offload] snapshot control thread did not stop within 2s",
            flush=True,
        )
        return
    _SNAPSHOT_CONTROL = None


def install(cfg: OffloadConfig) -> None:
    """Install the FusedMoE class patch (idempotent). Call in the scheduler
    child BEFORE model load. Paper runs require construction-time conversion."""
    global _ORIG_FORWARD, _ORIG_INIT, _CFG
    _CFG = cfg
    if cfg.snapshot_control and not cfg.stats_path:
        raise ValueError(
            "expert_offload.snapshot_control requires stats_path")
    if cfg.capacity <= 0:
        return
    if not cfg.load_time:
        raise ValueError(
            "expert_offload requires load_time=true in this artifact")
    if cfg.snapshot_control:
        _start_snapshot_control()
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    if _ORIG_FORWARD is None:
        _ORIG_FORWARD = FusedMoE.forward
        FusedMoE.forward = _patched_forward
        if cfg.snapshot_control:
            # atexit is LIFO: publish the last endpoint-bearing dump first,
            # then stop the control thread.
            atexit.register(_stop_snapshot_control)
        atexit.register(dump_stats)
        if not cfg.snapshot_control:
            _install_signal_handler()
    if cfg.load_time and _ORIG_INIT is None:
        _ORIG_INIT = FusedMoE.__init__
        FusedMoE.__init__ = _patched_init
    print(f"[expert_offload] FusedMoE patch installed: capacity={cfg.capacity}"
          f" load_time={cfg.load_time} stats={cfg.stats_path}", flush=True)


def _dump_stats_locked() -> tuple[dict, str] | None:
    global _DUMP_SEQ
    if not (_CFG.stats_path and _CACHES):
        return None
    if _CFG.snapshot_control:
        candidate_seq = _DUMP_SEQ + 1
    else:
        _DUMP_SEQ += 1
        candidate_seq = _DUMP_SEQ
    agg = _Stats()
    for c in _CACHES:
        s = c.stats
        for k in vars(agg):
            setattr(agg, k, getattr(agg, k) + getattr(s, k))
    payload = {
        "scheduler_pid": os.getpid(),
        "dump_seq": candidate_seq,
        "dump_unix_time": time.time(),
        "stats_mode": _CFG.stats_mode,
        "capacity": _CFG.capacity,
        "load_time": _CFG.load_time,
        "layers": len(_CACHES),
        "engagement": {
            "expected_layers": _CFG.expected_layers,
            "converted_layers": len(_CACHES),
            "complete": (
                _CFG.expected_layers is None
                or len(_CACHES) == _CFG.expected_layers
            ),
        },
        "memory": {
            "device": str(_CACHES[0].dev),
            "allocated_before_first_conversion_bytes": (
                _CACHES[0].gpu_allocated_before),
            "reserved_before_first_conversion_bytes": (
                _CACHES[0].gpu_reserved_before),
            "allocated_after_latest_conversion_bytes": (
                _CACHES[-1].gpu_allocated_after),
            "reserved_after_latest_conversion_bytes": (
                _CACHES[-1].gpu_reserved_after),
            "peak_allocated_through_latest_conversion_bytes": (
                _CACHES[-1].gpu_peak_through_conversion),
            "allocated_at_dump_bytes": torch.cuda.memory_allocated(
                _CACHES[0].dev),
            "reserved_at_dump_bytes": torch.cuda.memory_reserved(
                _CACHES[0].dev),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(
                _CACHES[0].dev),
        },
        "weights": {
            "formats": sorted({
                getattr(c, "weight_format", "unquantized_bf16")
                for c in _CACHES
            }),
            "cpu_master_bytes": sum(c.E * c.expert_bytes for c in _CACHES),
            "gpu_slot_bytes": sum(c.X * c.expert_bytes for c in _CACHES),
            "all_cpu_masters_loaded": all(
                c.load_complete() for c in _CACHES),
            "expected_bytes_h2d": sum(
                c.stats.misses * c.expert_bytes for c in _CACHES),
            "traffic_exact": agg.bytes_h2d == sum(
                c.stats.misses * c.expert_bytes for c in _CACHES),
            "retired_checkpoint_loaders": sum(
                int(getattr(c, "retired_weight_loaders", 0))
                for c in _CACHES
            ),
            "dead_checkpoint_parameters": sum(
                int(getattr(c, "dead_checkpoint_parameters", 0))
                for c in _CACHES
            ),
            "all_packed_raw_layouts_released": all(
                getattr(c, "weight_format", "unquantized_bf16")
                != "gptoss_static_mxfp4_sm120_triton_kernels"
                or getattr(c, "raw_checkpoint_layout_released", False)
                for c in _CACHES
            ),
            "master_devices": sorted({
                getattr(c, "master_device", "cpu") for c in _CACHES
            }),
        },
        "aggregate": vars(agg),
        "per_layer": [vars(c.stats) for c in _CACHES],
    }
    if _CFG.snapshot_control:
        if _SNAPSHOT_CONTROL is None:
            raise RuntimeError(
                "expert_offload snapshot control was not started")
        payload["snapshot_control"] = _SNAPSHOT_CONTROL["metadata"]
    stats_dir = os.path.dirname(os.path.abspath(_CFG.stats_path)) or "."
    os.makedirs(stats_dir, exist_ok=True)
    raw = json.dumps(payload, indent=1).encode("utf-8")
    fd, tmp = tempfile.mkstemp(prefix=".eo_stats_", suffix=".tmp", dir=stats_dir)
    try:
        os.chmod(tmp, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
        os.replace(tmp, _CFG.stats_path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    if not _CFG.snapshot_control:
        return payload, ""
    _DUMP_SEQ = candidate_seq
    return payload, hashlib.sha256(raw).hexdigest()


def dump_stats() -> dict | None:
    """Atomically publish one serialized snapshot and return its payload."""
    if _CFG.snapshot_control:
        with _DUMP_LOCK:
            written = _dump_stats_locked()
        return written[0] if written is not None else None
    # Preserve the pre-existing shared path, including its None return value.
    _dump_stats_locked()
    return None


# ------------------- scheduler process hook -------------------
def offload_config_from_server_args(server_args) -> OffloadConfig:
    try:
        override = json.loads(
            getattr(server_args, "json_model_override_args", "{}") or "{}")
    except json.JSONDecodeError:
        override = {}
    raw = override.get("expert_offload") or {}
    load_time = raw.get("load_time", False)
    if not isinstance(load_time, bool):
        raise ValueError("expert_offload.load_time must be a JSON boolean")
    forbidden = sorted(
        key for key in ("replay_path", "replay_metadata") if key in raw
    )
    if forbidden:
        raise ValueError(
            "this artifact exposes only pinned-CPU physical offload; "
            f"forbidden expert_offload keys: {forbidden}")
    master_device = raw.get("master_device", "cpu")
    if int(raw.get("capacity", 0)) > 0:
        if master_device not in ("cpu", "cuda"):
            raise ValueError(
                "expert_offload.master_device must be 'cpu' or 'cuda', "
                f"got {master_device!r}"
            )
        if master_device == "cuda" and not load_time:
            raise ValueError(
                "expert_offload.master_device='cuda' requires load_time=True"
            )

    stats_mode = raw.get("stats_mode", "full")
    if stats_mode not in ("full", "minimum"):
        raise ValueError(
            "expert_offload.stats_mode must be 'full' or 'minimum'")
    snapshot_control = raw.get("snapshot_control", False)
    if not isinstance(snapshot_control, bool):
        raise ValueError(
            "expert_offload.snapshot_control must be a JSON boolean")
    if snapshot_control and not raw.get("stats_path"):
        raise ValueError(
            "expert_offload.snapshot_control requires stats_path")

    return OffloadConfig(
        capacity=int(raw.get("capacity", 0)),
        stats_path=raw.get("stats_path"),
        dump_every=int(raw.get("dump_every", 512)),
        load_time=load_time,
        expected_layers=(
            None if raw.get("expected_layers") is None
            else int(raw["expected_layers"])
        ),
        stats_mode=stats_mode,
        snapshot_control=snapshot_control,
        master_device=master_device,
    )


def run_scheduler_process(server_args, port_args, gpu_id, tp_rank,
                          attn_cp_rank, moe_dp_rank, moe_ep_rank, pp_rank,
                          dp_rank, pipe_writer):
    """Drop-in for sglang run_scheduler_process (v0.5.12/v0.5.13 signature):
    installs the slot-cache patch, then delegates to moe_budget's hook so
    the budget filter (if configured) composes."""
    install(offload_config_from_server_args(server_args))
    import moe_budget.attach_sglang as ab
    return ab.run_scheduler_process(
        server_args, port_args, gpu_id, tp_rank, attn_cp_rank, moe_dp_rank,
        moe_ep_rank, pp_rank, dp_rank, pipe_writer)
