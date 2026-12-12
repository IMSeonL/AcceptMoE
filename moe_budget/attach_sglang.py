"""Attach §3 budgeting to SGLang EAGLE3 speculative decoding.

The adapter uses the official scheduler-process and model-registry seams:

  * sglang spawns scheduler children (spawn, not fork) and both `launch_server`
    and `Engine` officially accept `run_scheduler_process_func`
    (http_server.py:2371-2404, sglang 0.5.13). Under spawn the callable is
    pickled by module reference, so OUR `run_scheduler_process` runs in each
    child BEFORE model load and swaps
    `ModelRegistry.models["Qwen3MoeForCausalLM"]` for a budgeted subclass.
  * Config rides the official `--json-model-override-args` flag → lands on the
    hf config as `config.moe_budget` (configs/model_config.py:394).
  * Interception = per-instance rebind of `mlp.topk.forward`
    (qwen3_moe.py forward_normal: `self.topk(hidden_states, router_logits)`):
    mask router_logits to -inf outside the shortlist, call the original. With
    TopK `renormalize=True` (Qwen3 norm_topk_prob default) this is bit-equivalent
    to the HF prob-space reference; B<top_k
    masked experts get prob exactly 0 (expert(x)*0 = 0).
  * Positions: budgeting activates ONLY on TARGET_VERIFY forwards whose spec_info
    is EagleVerifyInput. Per-node tree depth = positions - seq_len (root 0),
    LIVE-CONFIRMED on the running engine (positions [5,6,6,6,6,7,7,7], seq_len 5
    → depth [0,1,1,1,1,2,2,2]). Layout is row-major
    [bs, draft_token_num]; one shortlist is computed PER REQUEST.

CUDA graph modes:
  * Legacy mask/PyTorch paths still require `--disable-cuda-graph` and
    `--disable-piecewise-cuda-graph`.
  * `graph_safe=True` is the bs=1 EAGLE verify path used by the current speed
    experiments. It forces Triton threshold + direct topk + inline precompute,
    and defaults to the `native_topk` integration mode so SGLang's TopK.forward
    stays intact while its platform dispatch calls the budgeted routing branch.
  * no GGUF quant (flips norm_topk_prob -> breaks the -inf-mask equivalence),
    no --enable-torch-compile.

Scope: bs>1 is handled by the per-request loop (each tree segment gets its own
shortlist), but the current EAGLE experiments run bs=1.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from typing import Optional

import torch

from .config import BudgetConfig, PAPER_PRIMARY_DEMAND_SCORE_MODE
from .selector import (
    aa_fixed_b_shortlist,
    build_accept_table,
    build_demand,
    count_topb_keep,
    masstk_topb_keep,
    select_experts,
)
from .telemetry import Telemetry


# --------------------------------------------------------------------------- #
# handle
# --------------------------------------------------------------------------- #
class SglangBudgetHandle:
    def __init__(
        self,
        model,
        cfg: BudgetConfig,
        mode: str,
        *,
        selector_backend: str = "pytorch",
        triton_variant: str = "threshold",
        topk_path: str = "mask",
        precompute_mode: str = "inline",
        integration_mode: str = "forward_patch",
        graph_safe: bool = False,
        selector_verify_path: Optional[str] = None,
    ):
        if mode not in ("fast", "instrumented"):
            raise ValueError(f"mode must be fast|instrumented, got {mode!r}")
        if selector_backend not in ("pytorch", "triton", "triton_verify"):
            raise ValueError(
                "selector_backend must be pytorch|triton|triton_verify, got "
                f"{selector_backend!r}")
        if topk_path not in ("mask", "direct", "compact"):
            raise ValueError(
                f"topk_path must be mask|direct|compact, got {topk_path!r}")
        if (cfg.method != "passthrough"
                and topk_path in ("direct", "compact")
                and selector_backend not in ("triton", "triton_verify")):
            raise ValueError(
                "topk_path='direct|compact' requires "
                "selector_backend=triton|triton_verify")
        if (cfg.method != "passthrough"
                and topk_path == "compact"
                and selector_backend != "triton"):
            raise ValueError(
                "topk_path='compact' requires selector_backend='triton'")
        if precompute_mode not in ("inline", "async"):
            raise ValueError(
                f"precompute_mode must be inline|async, got {precompute_mode!r}")
        if integration_mode not in ("forward_patch", "native_topk"):
            raise ValueError(
                "integration_mode must be forward_patch|native_topk, got "
                f"{integration_mode!r}")
        if graph_safe and cfg.method == "passthrough":
            if not (mode == "fast" and integration_mode == "native_topk"):
                raise ValueError(
                    "graph_safe passthrough requires fast + native_topk")
        elif graph_safe:
            graph_safe_method = (
                (cfg.method == "ours"
                 and cfg.auto_b_rule in ("kneedle", "effective_rank"))
                or cfg.method == "aa_fixed_b"
                or cfg.method == "uniform"
                or cfg.method in ("count_topb", "random_topb", "masstk_topb")
            )
            if not (mode == "fast"
                    and selector_backend == "triton"
                    and triton_variant == "threshold"
                    and topk_path == "direct"
                    and precompute_mode == "inline"
                    and graph_safe_method):
                raise ValueError(
                    "graph_safe currently supports only "
                    "fast + ours_kneedle|ours_effective_rank|aa_fixed_b|uniform "
                    "+ triton threshold "
                    "+ direct + inline")
        self.model = model
        self.cfg = cfg
        self.mode = mode
        self.selector_backend = selector_backend
        self.triton_variant = triton_variant
        self.topk_path = topk_path
        self.precompute_mode = precompute_mode
        self.integration_mode = integration_mode
        self.graph_safe = bool(graph_safe)
        self.telemetry: Optional[Telemetry] = (
            Telemetry() if mode == "instrumented" else None)
        self._positions: Optional[torch.Tensor] = None  # per-token tree depth
        self._block_n: Optional[int] = None              # draft_token_num
        self._token_weights: Optional[torch.Tensor] = None
        self._anchor_tokens: Optional[torch.Tensor] = None
        self._originals: dict = {}
        self._triton_buffers: dict = {}
        self._topk_id_buffers: dict = {}
        self._direct_routing_buffers: dict = {}
        self._accept_tables: dict = {}
        self._demand_tables: dict = {}
        self._demand_input_buffers: dict = {}
        self._precompute_streams: dict = {}
        self._precompute_event: Optional[torch.cuda.Event] = None
        self._precompute_waited = True
        self.telemetry_path: Optional[str] = None        # JSONL/JSON sidecar
        self.selector_verify_path = selector_verify_path
        self._selector_verify_n = 0
        self._selector_verify_cases: list[dict] = []
        self._selector_verify_divergent: list = []
        self._selector_verify_boundary: dict = {}
        self._select_experts_triton = None
        self._precompute_demand_inputs_triton = None
        self._precompute_demand_inputs_from_positions_bs1_triton = None
        self._masked_topk_ids_from_keep = None
        self._masked_topk_softmax_from_keep = None
        self._topk_softmax_from_shortlist = None
        self._uniform_select_experts_triton = None
        if selector_backend in ("triton", "triton_verify"):
            if triton_variant not in ("threshold", "boost", "iterative"):
                raise ValueError(
                    "triton_variant must be threshold|boost|iterative, got "
                    f"{triton_variant!r}")
            if cfg.method not in ("ours", "aa_fixed_b", "uniform",
                                  "count_topb", "random_topb",
                                  "masstk_topb"):
                raise ValueError(
                    f"selector_backend={selector_backend!r} currently supports "
                    "only method='ours', method='aa_fixed_b', method='uniform', "
                    "method='count_topb', method='random_topb', or "
                    "method='masstk_topb'")
            if (cfg.method == "ours"
                    and cfg.auto_b_rule not in ("kneedle", "effective_rank")):
                raise ValueError(
                    f"selector_backend={selector_backend!r} currently supports "
                    "only auto_b_rule='kneedle' or 'effective_rank'")
            if cfg.method in ("ours", "aa_fixed_b") and cfg.normalize_mode == "cap_k":
                raise ValueError(
                    f"selector_backend={selector_backend!r} does not support "
                    "normalize_mode='cap_k'")
            if cfg.method == "aa_fixed_b" and not cfg.uniform_b:
                raise ValueError("method='aa_fixed_b' requires uniform_b")
            if cfg.method == "aa_fixed_b" and topk_path == "compact":
                raise ValueError(
                    "method='aa_fixed_b' supports only topk_path='mask' or 'direct'")
            if cfg.method == "uniform" and topk_path == "compact":
                raise ValueError(
                    "method='uniform' supports only topk_path='mask' or 'direct'")
            from . import triton_selector
            if triton_selector.triton is None:
                raise ImportError(
                    f"selector_backend={selector_backend!r} requires the triton package")
            self._select_experts_triton = triton_selector.select_experts_triton
            self._precompute_demand_inputs_triton = (
                triton_selector.precompute_demand_inputs_triton)
            self._precompute_demand_inputs_from_positions_bs1_triton = (
                triton_selector.precompute_demand_inputs_from_positions_bs1_triton)
            self._masked_topk_ids_from_keep = (
                triton_selector.masked_topk_ids_from_keep)
            self._masked_topk_softmax_from_keep = (
                triton_selector.masked_topk_softmax_from_keep)
            self._topk_softmax_from_shortlist = (
                triton_selector.topk_softmax_from_shortlist)
            self._uniform_select_experts_triton = (
                triton_selector.uniform_select_experts_triton)

    def set_positions(self, positions: Optional[torch.Tensor],
                      block_n: Optional[int] = None) -> None:
        self._positions = positions
        self._block_n = block_n
        self._token_weights = None
        self._anchor_tokens = None
        self._precompute_event = None
        self._precompute_waited = True
        if (positions is not None and block_n is not None
                and self.selector_backend in ("triton", "triton_verify")
                and self.cfg.method in ("ours", "aa_fixed_b")):
            if self._precompute_demand_inputs_triton is not None:
                importance_table, anchor_table = self.demand_tables(
                    int(block_n), positions.device)
                buffers = self.demand_input_buffers(
                    int(positions.shape[0]), positions.device)
                if self.precompute_mode == "async":
                    stream = self.precompute_stream(positions.device)
                    current = torch.cuda.current_stream(positions.device)
                    stream.wait_stream(current)
                    ctx = torch.cuda.stream(stream)
                else:
                    stream = None
                    ctx = torch.cuda.stream(torch.cuda.current_stream(positions.device))
                with ctx:
                    self._token_weights, self._anchor_tokens = (
                        self._precompute_demand_inputs_triton(
                            positions,
                            importance_table,
                            anchor_table,
                            segment_n=int(block_n),
                            normalize_mode=self.cfg.normalize_mode,
                            token_weights_buffer=buffers["token_weights"],
                            anchor_tokens_buffer=buffers["anchor_tokens"],
                        ))
                    if stream is not None:
                        event = torch.cuda.Event()
                        event.record(stream)
                        self._precompute_event = event
                        self._precompute_waited = False
            else:
                accept_table = self.accept_table(int(block_n), positions.device)
                self._token_weights, self._anchor_tokens = _precompute_demand_inputs(
                    positions, block_n, self.cfg, accept_table=accept_table)

    def set_positions_from_absolute_bs1(
        self,
        positions: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
        block_n: Optional[int] = None,
    ) -> None:
        self._positions = positions
        self._block_n = block_n
        self._token_weights = None
        self._anchor_tokens = None
        self._precompute_event = None
        self._precompute_waited = True
        if positions is None or seq_lens is None or block_n is None:
            return
        if not self.graph_safe:
            raise RuntimeError("set_positions_from_absolute_bs1 requires graph_safe")
        if int(positions.shape[0]) != int(block_n):
            raise RuntimeError(
                "moe_budget graph_safe currently supports only bs=1 "
                f"(positions={int(positions.shape[0])}, block_n={int(block_n)})")
        if int(seq_lens.shape[0]) != 1:
            raise RuntimeError(
                "moe_budget graph_safe currently supports only bs=1 "
                f"(seq_lens={int(seq_lens.shape[0])})")
        if self.cfg.method in ("passthrough", "uniform",
                               "count_topb", "random_topb", "masstk_topb"):
            return
        importance_table, anchor_table = self.demand_tables(
            int(block_n), positions.device)
        buffers = self.demand_input_buffers(int(block_n), positions.device)
        self._token_weights, self._anchor_tokens = (
            self._precompute_demand_inputs_from_positions_bs1_triton(
                positions,
                seq_lens,
                importance_table,
                anchor_table,
                segment_n=int(block_n),
                normalize_mode=self.cfg.normalize_mode,
                token_weights_buffer=buffers["token_weights"],
                anchor_tokens_buffer=buffers["anchor_tokens"],
            ))

    def detach(self) -> None:
        for topk_mod, restore in self._originals.items():
            if isinstance(restore, tuple):
                attr, orig = restore
                setattr(topk_mod, attr, orig)
            else:  # Backward compatibility with older in-memory handles.
                topk_mod.forward = restore
        self._originals.clear()
        self._positions = None
        self._token_weights = None
        self._anchor_tokens = None
        self._precompute_event = None
        self._precompute_waited = True

    def _device_key(self, device: torch.device) -> tuple[str, int | None]:
        return (device.type, device.index)

    def precompute_stream(self, device: torch.device) -> torch.cuda.Stream:
        key = self._device_key(device)
        stream = self._precompute_streams.get(key)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._precompute_streams[key] = stream
        return stream

    def wait_for_precompute(self, device: torch.device) -> None:
        if self._precompute_waited or self._precompute_event is None:
            return
        torch.cuda.current_stream(device).wait_event(self._precompute_event)
        self._precompute_waited = True

    def triton_buffers(self, E: int, device: torch.device) -> dict:
        key = (device.type, device.index, int(E))
        buffers = self._triton_buffers.get(key)
        if buffers is None:
            buffers = {
                "demand_buffer": torch.empty(E, device=device, dtype=torch.float32),
                "anchor_buffer": torch.empty(E, device=device, dtype=torch.bool),
                "keep_buffer": torch.empty(E, device=device, dtype=torch.bool),
                "shortlist_buffer": torch.empty(E, device=device, dtype=torch.int32),
                "stats_buffer": torch.empty(3, device=device, dtype=torch.int32),
            }
            self._triton_buffers[key] = buffers
        return buffers

    def topk_ids_buffer(
        self,
        T: int,
        top_k: int,
        device: torch.device,
    ) -> torch.Tensor:
        key = (device.type, device.index, int(T), int(top_k), "topk_ids")
        ids = self._topk_id_buffers.get(key)
        if ids is None:
            ids = torch.empty(
                (int(T), int(top_k)), device=device, dtype=torch.int32)
            self._topk_id_buffers[key] = ids
        return ids

    def direct_routing_buffers(
        self,
        T: int,
        E: int,
        top_k: int,
        device: torch.device,
        gate_dtype: torch.dtype,
    ):
        key = (
            device.type,
            device.index,
            int(T),
            int(E),
            int(top_k),
            gate_dtype,
            "direct_routing",
        )
        buffers = self._direct_routing_buffers.get(key)
        if buffers is None:
            from .sglang_triton_routing import make_direct_routing_buffers
            buffers = make_direct_routing_buffers(
                T=int(T),
                E=int(E),
                top_k=int(top_k),
                device=device,
                gate_dtype=gate_dtype,
            )
            self._direct_routing_buffers[key] = buffers
        return buffers

    def accept_table(self, block_n: int, device: torch.device) -> torch.Tensor:
        key = (device.type, device.index, int(block_n))
        table = self._accept_tables.get(key)
        if table is None:
            table = build_accept_table(
                self.cfg.accept_rates,
                int(block_n),
                dtype=torch.float32,
                device=device,
            )
            self._accept_tables[key] = table
        return table

    def demand_tables(
        self, block_n: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (device.type, device.index, int(block_n))
        tables = self._demand_tables.get(key)
        if tables is None:
            accept_table = self.accept_table(block_n, device)
            importance_table = accept_table ** float(self.cfg.beta)
            anchor_table = torch.zeros(
                accept_table.numel(), device=device, dtype=torch.bool)
            for d in self.cfg.anchor_depths:
                d_int = int(d)
                if 0 <= d_int < int(anchor_table.numel()):
                    anchor_table[d_int] = True
            tables = (importance_table.contiguous(), anchor_table.contiguous())
            self._demand_tables[key] = tables
        return tables

    def demand_input_buffers(self, T: int, device: torch.device) -> dict:
        key = (device.type, device.index, int(T))
        buffers = self._demand_input_buffers.get(key)
        if buffers is None:
            buffers = {
                "token_weights": torch.empty(T, device=device, dtype=torch.float32),
                "anchor_tokens": torch.empty(T, device=device, dtype=torch.bool),
            }
            self._demand_input_buffers[key] = buffers
        return buffers

def _token_weights_for_segment(
    depth: torch.Tensor,
    cfg: BudgetConfig,
    accept_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute per-token demand weights for one request tree segment."""
    if depth.ndim != 1:
        raise ValueError("depth must have shape (T,)")
    if depth.numel() == 0:
        return (
            torch.empty(0, device=depth.device, dtype=torch.float32),
            torch.empty(0, device=depth.device, dtype=torch.bool),
        )
    if cfg.normalize_mode not in ("bin", "dn_linear", "dn_sqrt"):
        raise ValueError(
            "Triton selector precompute supports normalize_mode bin|dn_linear|dn_sqrt; "
            f"got {cfg.normalize_mode!r}")
    depth = depth.to(dtype=torch.long)
    importance = accept_table[depth] ** float(cfg.beta)
    if cfg.normalize_mode == "bin":
        weights = importance
    else:
        count_table = torch.bincount(
            depth, minlength=int(accept_table.numel())).to(torch.float32)
        count_table = count_table.clamp(min=1.0)
        counts = count_table[depth].clamp(min=1.0)
        weights = (importance / counts if cfg.normalize_mode == "dn_linear"
                   else importance / torch.sqrt(counts))

    anchor = torch.zeros(depth.numel(), device=depth.device, dtype=torch.bool)
    for d in cfg.anchor_depths:
        anchor = anchor | (depth == int(d))
    return weights.contiguous(), anchor.contiguous()


def _precompute_demand_inputs(
    depth: torch.Tensor,
    block_n: int,
    cfg: BudgetConfig,
    *,
    accept_table: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute token weights and anchor-token flags once per verify forward.

    The expert demand itself is still layer-local because it depends on each
    layer's router top-k.  These per-token weights are the reusable part.
    """
    if block_n <= 0:
        raise ValueError(f"block_n must be positive, got {block_n}")
    if depth.ndim != 1:
        raise ValueError("depth must have shape (T,)")
    T = int(depth.shape[0])
    if T % int(block_n) != 0:
        raise ValueError(f"depth len {T} must be a multiple of block_n={block_n}")
    depth = depth.to(dtype=torch.long)
    if accept_table is None:
        accept_table = build_accept_table(
            cfg.accept_rates,
            int(block_n),
            dtype=torch.float32,
            device=depth.device,
        )
    weights = torch.empty(T, device=depth.device, dtype=torch.float32)
    anchor = torch.empty(T, device=depth.device, dtype=torch.bool)
    bs = T // int(block_n)
    for r in range(bs):
        lo, hi = r * int(block_n), (r + 1) * int(block_n)
        w_seg, a_seg = _token_weights_for_segment(depth[lo:hi], cfg, accept_table)
        weights[lo:hi] = w_seg
        anchor[lo:hi] = a_seg
    return weights.contiguous(), anchor.contiguous()


# --------------------------------------------------------------------------- #
# config from hf_config (--json-model-override-args)
# --------------------------------------------------------------------------- #
def budget_config_from_raw(raw: dict) -> BudgetConfig:
    accept_rates: dict = {}
    if raw.get("accept_rates_path"):
        from .config import load_accept_rates
        accept_rates = load_accept_rates(raw["accept_rates_path"])
    elif raw.get("accept_rates"):
        for k, v in raw["accept_rates"].items():  # JSON keys arrive as strings
            accept_rates["default" if str(k) == "default" else int(k)] = float(v)
    return BudgetConfig(
        method=raw.get("method", "ours"),
        accept_rates=accept_rates,
        beta=float(raw.get("beta", 0.5)),
        beta_mode=raw.get("beta_mode", "fixed"),
        target_tau=float(raw.get("target_tau", 0.7)),
        auto_b_rule=raw.get("auto_b_rule", "effective_rank") or None,
        normalize_mode=raw.get("normalize_mode", "dn_sqrt"),
        demand_score_mode=raw.get(
            "demand_score_mode", PAPER_PRIMARY_DEMAND_SCORE_MODE),
        anchor_depths=tuple(raw.get("anchor_depths", (0,))),
        uniform_b=raw.get("uniform_b"),
        mass_renorm=bool(raw.get("mass_renorm", False)))


# --------------------------------------------------------------------------- #
# positions from ForwardBatch (EAGLE verify only)
# --------------------------------------------------------------------------- #
_DEPTH_DEBUG_LEFT = [int(os.environ.get("MOE_BUDGET_DEBUG_DEPTH", "0"))]


def eagle_tree_positions(forward_batch):
    """(depth, n) on an EAGLE TARGET_VERIFY forward, else (None, None).

    depth_t = positions_t - seq_len[req(t)] = EAGLE relative tree depth (root 0).
    Layout is row-major [bs, n] with n = draft_token_num.
    """
    if not forward_batch.forward_mode.is_target_verify():
        return None, None
    from sglang.srt.speculative.eagle_info import EagleVerifyInput
    si = forward_batch.spec_info
    if not isinstance(si, EagleVerifyInput):
        return None, None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "moe_budget: CUDA-graph capture reached the budgeted path — launch "
            "with --disable-cuda-graph and --disable-piecewise-cuda-graph")
    n = int(si.draft_token_num)
    positions = si.positions
    T = int(positions.shape[0])
    if T == 0 or T % n != 0:
        raise RuntimeError(
            f"moe_budget: verify T={T} not a multiple of draft_token_num n={n} "
            f"— layout contract violated, refusing to guess")
    bs = T // n
    seq_lens = forward_batch.seq_lens.to(positions.device)
    if seq_lens.numel() != bs:
        raise RuntimeError(
            f"moe_budget: seq_lens has {seq_lens.numel()} entries but bs={bs}")
    depth = positions.long() - torch.repeat_interleave(seq_lens.long(), n)
    if _DEPTH_DEBUG_LEFT[0] > 0:
        _DEPTH_DEBUG_LEFT[0] -= 1
        d_host = depth.detach().cpu()
        import collections as _c
        hist = dict(sorted(_c.Counter(d_host.tolist()).items()))
        print(f"[moe_budget/DEPTH_DEBUG] n={n} bs={bs} "
              f"pos[:8]={positions[:8].tolist()} "
              f"seq_lens={seq_lens.tolist()[:4]} "
              f"depth_hist={hist} n_depth0={int((d_host == 0).sum())}",
              flush=True)
    return depth, n


def eagle_verify_block_n(forward_batch) -> Optional[int]:
    if not forward_batch.forward_mode.is_target_verify():
        return None
    from sglang.srt.speculative.eagle_info import EagleVerifyInput
    si = forward_batch.spec_info
    if not isinstance(si, EagleVerifyInput):
        return None
    return int(si.draft_token_num)


# --------------------------------------------------------------------------- #
# telemetry sidecar (overwritten periodically; survives the child's SIGTERM)
# --------------------------------------------------------------------------- #
def _dump_sidecar(handle: SglangBudgetHandle) -> None:
    import json
    import os
    import tempfile
    summ = handle.telemetry.summary()
    summ["method"] = handle.cfg.method
    summ["uniform_b"] = handle.cfg.uniform_b
    summ["auto_b_rule"] = handle.cfg.auto_b_rule
    if os.environ.get("MOE_BUDGET_TELEMETRY_CALLS") == "1":
        summ["calls"] = handle.telemetry.calls
    d = os.path.dirname(handle.telemetry_path) or "."
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tel_")
    with os.fdopen(fd, "w") as f:
        json.dump(summ, f)
    os.replace(tmp, handle.telemetry_path)


def _record_telemetry(handle: SglangBudgetHandle, *, B: int, n_anchor: int,
                      T: int, beta: Optional[float],
                      natural_B: Optional[int] = None,
                      layer_id: Optional[int] = None) -> None:
    if handle.telemetry is None:
        return
    handle.telemetry.record(
        B=B, n_anchor=n_anchor, T=T, beta=beta, natural_B=natural_B,
        layer_id=layer_id)
    calls_path = os.environ.get("MOE_BUDGET_TELEMETRY_CALLS_PATH")
    if calls_path:
        with open(calls_path, "a", encoding="utf-8", buffering=1) as stream:
            stream.write(json.dumps(
                handle.telemetry.calls[-1], sort_keys=True) + "\n")
    # The scheduler child has no client-visible exit path for telemetry. Write a
    # self-describing JSON sidecar periodically, and echo sparse summaries for
    # long runs.
    nc = handle.telemetry.n_calls
    if handle.telemetry_path and (nc % 100 == 0):
        _dump_sidecar(handle)
    if nc % 20_000 == 0:
        print("[moe_budget/sglang] TELEMETRY "
              f"{handle.telemetry.summary()}", flush=True)


def _dump_selector_verify(handle: SglangBudgetHandle,
                          status: str = "pass") -> None:
    if not handle.selector_verify_path:
        return
    payload = {
        "checked": handle._selector_verify_n,
        "stored_cases": handle._selector_verify_cases,
        "boundary_divergences": dict(handle._selector_verify_boundary),
        "divergent_cases": handle._selector_verify_divergent,
        "status": status,
    }
    d = os.path.dirname(handle.selector_verify_path) or "."
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".selector_verify_")
    with os.fdopen(fd, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, handle.selector_verify_path)


def _classify_selector_divergence(handle, *, router_logits, depth, top_k,
                                  triton_keep, triton_stats, py_keep,
                                  py_shortlist, py_anchor) -> dict:
    """Classify a triton-vs-pytorch keep-set divergence (see module note in
    the formal implementation): 'tie' and 'ceil' are provable fp-boundary
    artifacts of two correct implementations; 'hard' is a real bug."""
    E = router_logits.shape[1]
    device = router_logits.device
    diff = torch.nonzero(triton_keep ^ py_keep, as_tuple=False).reshape(-1)
    out = {"class": "hard",
           "diff": diff.detach().cpu().tolist(),
           "py_B": int(py_shortlist.numel()),
           "triton_B": int(triton_keep.sum().item())}
    if diff.numel() > 4:
        out["reason"] = "divergence too large for a boundary artifact"
        return out
    anchor_mask = torch.zeros(E, dtype=torch.bool, device=device)
    anchor_mask[py_anchor.to(device=device, dtype=torch.long)] = True
    if bool((anchor_mask & (triton_keep ^ py_keep)).any()):
        out["reason"] = "divergence touches anchor experts"
        return out
    if int(triton_stats[1].item()) != int(py_anchor.numel()):
        out["reason"] = "anchor counts differ"
        return out
    probs = torch.softmax(router_logits.float(), dim=-1)
    demand = build_demand(probs, depth, handle.cfg.accept_rates,
                          handle.cfg.beta, int(top_k),
                          handle.cfg.normalize_mode,
                          handle.cfg.demand_score_mode).float()
    dvals = demand[diff]
    tol = 1e-5 * float(dvals.abs().max().item()) + 1e-9
    d_b = out["triton_B"] - out["py_B"]
    if d_b == 0:
        spread = float(dvals.max().item() - dvals.min().item())
        if spread <= tol:
            out.update({"class": "tie", "tie_spread": spread})
        else:
            out.update({"reason": "same B but divergent demands not tied",
                        "tie_spread": spread, "tol": tol})
        return out
    rule = (handle.cfg.auto_b_rule or "effective_rank")
    if abs(d_b) == 1 and handle.cfg.method == "ours" and rule == "effective_rank":
        d_res = demand.masked_fill(anchor_mask, float("-inf"))
        sorted_d, _ = torch.sort(d_res, descending=True)
        sdc = torch.where(torch.isinf(sorted_d),
                          torch.zeros_like(sorted_d), sorted_d)
        total = float(sdc.sum().item())
        if total > 1e-12:
            p_ = sdc / sdc.sum()
            h = -(p_ * torch.log(p_ + 1e-12)).sum()
            er = float(torch.exp(h).item())
        else:
            er = 1.0
        er_frac = min(er - math.floor(er), math.ceil(er) - er)
        n_shared = min(out["py_B"], out["triton_B"]) - int(py_anchor.numel())
        boundary = float(sdc[max(n_shared - 1, 0)].item())
        out.update({"er": er, "er_frac": er_frac,
                    "boundary_demand": boundary})
        if er_frac <= 1e-3 and float(dvals.max().item()) <= boundary + tol:
            out["class"] = "ceil"
        else:
            out["reason"] = ("B off by one but er not at a ceil boundary "
                             "or divergent experts above the boundary")
        return out
    out["reason"] = f"delta_B={d_b} unexplained"
    return out


def _selector_verify_case(
    handle: SglangBudgetHandle,
    *,
    router_logits: torch.Tensor,
    depth: torch.Tensor,
    token_weights: torch.Tensor,
    anchor_tokens: torch.Tensor,
    top_k: int,
    triton_keep: torch.Tensor,
    triton_stats: torch.Tensor,
    py_shortlist: torch.Tensor,
    py_anchor: torch.Tensor,
    py_n_residual: torch.Tensor,
) -> None:
    """Assert live Triton selector output equals the PyTorch reference.

    This is intentionally called on the real SGLang verify-path tensors.  It is
    a correctness mode, not a performance mode.
    """
    device = router_logits.device
    E = router_logits.shape[1]
    py_keep = torch.zeros(E, dtype=torch.bool, device=device)
    py_keep[py_shortlist.to(device=device, dtype=torch.long)] = True
    handle._selector_verify_n += 1
    if not torch.equal(triton_keep, py_keep):
        verdict = _classify_selector_divergence(
            handle, router_logits=router_logits, depth=depth, top_k=top_k,
            triton_keep=triton_keep, triton_stats=triton_stats,
            py_keep=py_keep, py_shortlist=py_shortlist, py_anchor=py_anchor)
        cls = verdict["class"]
        handle._selector_verify_boundary[cls] = (
            handle._selector_verify_boundary.get(cls, 0) + 1)
        if len(handle._selector_verify_divergent) < 8:
            handle._selector_verify_divergent.append(
                {"case_id": handle._selector_verify_n, **verdict})
        if cls == "hard":
            _dump_selector_verify(handle, status="hard_mismatch")
            raise RuntimeError(
                "moe_budget: Triton selector mismatch on live SGLang input "
                f"(checked={handle._selector_verify_n}, "
                f"T={router_logits.shape[0]}, E={E}, top_k={top_k}, "
                f"verdict={verdict})")
        # 'tie'/'ceil': provable fp-boundary divergence between two correct
        # implementations of the same math - counted + stored, never silent
        _dump_selector_verify(handle)
        return

    if len(handle._selector_verify_cases) >= 8:
        if handle._selector_verify_n % 100 == 0:
            _dump_selector_verify(handle)
        return

    with torch.no_grad():
        top_vals, top_idx = torch.topk(router_logits.float(), int(top_k), dim=1)
        case = {
            "case_id": handle._selector_verify_n,
            "T": int(router_logits.shape[0]),
            "E": int(E),
            "top_k": int(top_k),
            "B": int(py_shortlist.numel()),
            "n_anchor": int(py_anchor.numel()),
            "n_residual_py": int(py_n_residual.item()),
            "n_residual_triton": int(triton_stats[2].item()),
            "depth": depth.detach().to("cpu", torch.long).tolist(),
            "token_weights": [
                round(float(x), 8)
                for x in token_weights.detach().to("cpu", torch.float32).tolist()
            ],
            "anchor_tokens": anchor_tokens.detach().to("cpu", torch.bool).tolist(),
            "py_shortlist": py_shortlist.detach().to("cpu", torch.long).tolist(),
            "triton_shortlist": torch.nonzero(
                triton_keep, as_tuple=False).reshape(-1).detach().to(
                    "cpu", torch.long).tolist(),
            "topk_idx_by_token": top_idx.detach().to("cpu", torch.long).tolist(),
            "topk_logits_by_token": [
                [round(float(v), 6) for v in row]
                for row in top_vals.detach().to("cpu", torch.float32).tolist()
            ],
        }
    handle._selector_verify_cases.append(case)
    _dump_selector_verify(handle)


# --------------------------------------------------------------------------- #
# TopK wrapper (the single interception point; covers all topk call sites)
# --------------------------------------------------------------------------- #
def _supports_direct_topk(topk_config) -> bool:
    """Direct path currently covers the simple Qwen3 softmax+renorm TopK case."""
    if topk_config is None:
        return False
    return (
        getattr(topk_config, "scoring_func", None) == "softmax"
        and bool(getattr(topk_config, "renormalize", False))
        and not bool(getattr(topk_config, "use_grouped_topk", False))
        and int(getattr(topk_config, "num_fused_shared_experts", 0) or 0) == 0
        and getattr(topk_config, "custom_routing_function", None) is None
        and getattr(topk_config, "correction_bias", None) is None
        and not bool(getattr(
            topk_config, "apply_routed_scaling_factor_on_output", False))
    )


def _standard_topk_output(topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                          router_logits: torch.Tensor):
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    return StandardTopKOutput(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        router_logits=router_logits,
    )


def _residency_apply_if_active(original_forward, router_logits_seg,
                               keep_vec, top_k, demand=None) -> None:
    """Apply the live-slot physical residency stage when configured."""
    from . import physical_residency
    if not physical_residency.active():
        return
    topk_mod = getattr(original_forward, "__self__", original_forward)
    physical_residency.apply(
        topk_mod, router_logits_seg, keep_vec, int(top_k), demand=demand)


def _residency_demand_needed(handle) -> bool:
    from . import physical_residency
    return handle.cfg.method == "ours" and physical_residency.demand_needed()


def _make_topk_wrapper(handle: SglangBudgetHandle, original_forward, top_k: int,
                       topk_config=None):
    direct_topk = (
        handle.topk_path in ("direct", "compact")
        and handle.cfg.method in ("ours", "aa_fixed_b", "uniform")
        and handle.selector_backend in ("triton", "triton_verify")
        and _supports_direct_topk(topk_config)
    )
    compact_direct_topk = (
        direct_topk
        and handle.topk_path == "compact"
        and handle.selector_backend == "triton"
        and handle.triton_variant == "threshold"
        and handle._topk_softmax_from_shortlist is not None
    )
    from . import physical_residency
    topk_module = getattr(original_forward, "__self__", original_forward)
    layer_id = getattr(topk_module, "_acceptmoe_layer_id", None)
    if physical_residency.active():
        if direct_topk:
            raise RuntimeError(
                "physical residency requires the mask topk path "
                "(direct/compact topk bypasses the keep mask)")
        if handle.cfg.method != "ours":
            raise RuntimeError("physical residency requires method='ours'")

    def wrapped(hidden_states, router_logits, *args, **kwargs):
        pos = handle._positions
        if pos is None:
            return original_forward(hidden_states, router_logits, *args, **kwargs)
        if handle.cfg.method == "passthrough":
            return original_forward(hidden_states, router_logits, *args, **kwargs)
        T, E = router_logits.shape
        if pos.shape[0] != T:
            raise RuntimeError(
                f"moe_budget: positions len {pos.shape[0]} != tokens {T}")
        n = handle._block_n
        bs = T // n
        if handle.graph_safe and bs != 1:
            raise RuntimeError(
                f"moe_budget graph_safe currently supports only bs=1, got bs={bs}")
        if handle.selector_backend in ("triton", "triton_verify"):
            handle.wait_for_precompute(router_logits.device)
        if direct_topk:
            topk_weights = torch.empty(
                (T, int(top_k)), dtype=torch.float32, device=router_logits.device)
            topk_ids = torch.empty(
                (T, int(top_k)), dtype=torch.int32, device=router_logits.device)
            keep = None
        else:
            keep = torch.zeros((T, E), dtype=torch.bool, device=router_logits.device)
        for r in range(bs):  # one shortlist PER REQUEST tree segment
            lo, hi = r * n, (r + 1) * n
            if (handle.cfg.method in ("ours", "aa_fixed_b")
                    and handle.selector_backend in ("triton", "triton_verify")):
                if handle._token_weights is None or handle._anchor_tokens is None:
                    raise RuntimeError(
                        "moe_budget: Triton selector missing precomputed token weights")
                triton_buffers = handle.triton_buffers(E, router_logits.device)
                selector_buffers = triton_buffers
                if not compact_direct_topk:
                    selector_buffers = {
                        k: v for k, v in triton_buffers.items()
                        if k != "shortlist_buffer"
                    }
                sel = handle._select_experts_triton(
                    router_logits[lo:hi],
                    handle._token_weights[lo:hi],
                    top_k=top_k,
                    anchor_tokens=handle._anchor_tokens[lo:hi],
                    variant=handle.triton_variant,
                    auto_b_rule=(
                        (handle.cfg.auto_b_rule or "effective_rank")
                        if handle.cfg.method == "ours"
                        else "kneedle"),
                    demand_score_mode=handle.cfg.demand_score_mode,
                    fixed_b=(handle.cfg.uniform_b
                             if handle.cfg.method == "aa_fixed_b" else None),
                    return_shortlist=False,
                    **selector_buffers,
                )
                if compact_direct_topk:
                    handle._topk_softmax_from_shortlist(
                        router_logits[lo:hi],
                        triton_buffers["shortlist_buffer"],
                        triton_buffers["stats_buffer"],
                        top_k=top_k,
                        topk_weights_buffer=topk_weights[lo:hi],
                        topk_ids_buffer=topk_ids[lo:hi],
                    )
                elif direct_topk:
                    handle._masked_topk_softmax_from_keep(
                        router_logits[lo:hi],
                        sel.keep_expert,
                        top_k=top_k,
                        topk_weights_buffer=topk_weights[lo:hi],
                        topk_ids_buffer=topk_ids[lo:hi],
                    )
                else:
                    residency_demand = None
                    if _residency_demand_needed(handle):
                        residency_demand = build_demand(
                            torch.softmax(
                                router_logits[lo:hi].float(), dim=-1),
                            pos[lo:hi], handle.cfg.accept_rates,
                            handle.cfg.beta, top_k,
                            handle.cfg.normalize_mode,
                            handle.cfg.demand_score_mode)
                    _residency_apply_if_active(
                        original_forward, router_logits[lo:hi],
                        sel.keep_expert, top_k, demand=residency_demand)
                    keep[lo:hi] = sel.keep_expert.unsqueeze(0)
                if handle.selector_backend == "triton_verify":
                    probs = torch.softmax(router_logits[lo:hi].float(), dim=-1)
                    if handle.cfg.method == "aa_fixed_b":
                        py_shortlist = aa_fixed_b_shortlist(
                            probs, pos[lo:hi],
                            accept_rates=handle.cfg.accept_rates,
                            beta=handle.cfg.beta,
                            k=top_k,
                            b=int(handle.cfg.uniform_b),
                            anchor_depths=handle.cfg.anchor_depths,
                            normalize_mode=handle.cfg.normalize_mode,
                            demand_score_mode=handle.cfg.demand_score_mode)
                        token_topk = torch.topk(probs, top_k, dim=1).indices
                        anchor_token_mask = handle._anchor_tokens[lo:hi].to(
                            dtype=torch.bool)
                        if bool(anchor_token_mask.any()):
                            py_anchor = torch.sort(torch.unique(
                                token_topk[anchor_token_mask].reshape(-1)))[0]
                        else:
                            py_anchor = torch.empty(
                                0, device=probs.device, dtype=torch.long)
                        py_n_residual = torch.tensor(
                            max(0, int(py_shortlist.numel()) - int(py_anchor.numel())),
                            device=probs.device,
                            dtype=torch.long,
                        )
                    else:
                        res = select_experts(
                            probs, pos[lo:hi],
                            accept_rates=handle.cfg.accept_rates,
                            beta=handle.cfg.beta,
                            k=top_k, target_tau=handle.cfg.target_tau,
                            auto_b_rule=handle.cfg.auto_b_rule,
                            anchor_depths=handle.cfg.anchor_depths,
                            normalize_mode=handle.cfg.normalize_mode,
                            demand_score_mode=handle.cfg.demand_score_mode)
                        py_shortlist = res.shortlist
                        py_anchor = res.anchor
                        py_n_residual = res.n_residual
                    _selector_verify_case(
                        handle,
                        router_logits=router_logits[lo:hi],
                        depth=pos[lo:hi],
                        token_weights=handle._token_weights[lo:hi],
                        anchor_tokens=handle._anchor_tokens[lo:hi],
                        top_k=top_k,
                        triton_keep=sel.keep_expert,
                        triton_stats=sel.stats,
                        py_shortlist=py_shortlist,
                        py_anchor=py_anchor,
                        py_n_residual=py_n_residual,
                    )
                if handle.telemetry is not None:
                    stats = sel.stats
                    _record_telemetry(handle,
                                      B=int(stats[0].item()),
                                      n_anchor=int(stats[1].item()),
                                      T=n,
                                      beta=handle.cfg.beta,
                                      layer_id=layer_id)
            elif handle.cfg.method in ("ours", "aa_fixed_b"):
                probs = torch.softmax(router_logits[lo:hi].float(), dim=-1)
                if handle.cfg.method == "aa_fixed_b":
                    shortlist = aa_fixed_b_shortlist(
                        probs, pos[lo:hi],
                        accept_rates=handle.cfg.accept_rates,
                        beta=handle.cfg.beta,
                        k=top_k,
                        b=int(handle.cfg.uniform_b),
                        anchor_depths=handle.cfg.anchor_depths,
                        normalize_mode=handle.cfg.normalize_mode,
                        demand_score_mode=handle.cfg.demand_score_mode)
                    token_topk = torch.topk(probs, top_k, dim=1).indices
                    anchor_token_mask = torch.zeros(
                        hi - lo, device=probs.device, dtype=torch.bool)
                    for d in handle.cfg.anchor_depths:
                        anchor_token_mask = (
                            anchor_token_mask | (pos[lo:hi] == int(d)))
                    if bool(anchor_token_mask.any()):
                        n_anchor = int(torch.unique(
                            token_topk[anchor_token_mask].reshape(-1)).numel())
                    else:
                        n_anchor = 0
                else:
                    res = select_experts(
                        probs, pos[lo:hi],
                        accept_rates=handle.cfg.accept_rates, beta=handle.cfg.beta,
                        k=top_k, target_tau=handle.cfg.target_tau,
                            auto_b_rule=handle.cfg.auto_b_rule,
                            anchor_depths=handle.cfg.anchor_depths,
                            normalize_mode=handle.cfg.normalize_mode,
                            demand_score_mode=handle.cfg.demand_score_mode)
                    shortlist, n_anchor = res.shortlist, int(res.anchor.numel())
                if direct_topk:
                    raise RuntimeError(
                        "moe_budget: direct topk currently requires Triton selector")
                keep_vec = torch.zeros(
                    E, dtype=torch.bool, device=router_logits.device)
                keep_vec[shortlist] = True
                diagnostic_demand = None
                if _residency_demand_needed(handle):
                    diagnostic_demand = build_demand(
                        probs, pos[lo:hi], handle.cfg.accept_rates,
                        handle.cfg.beta, top_k, handle.cfg.normalize_mode,
                        handle.cfg.demand_score_mode)
                _residency_apply_if_active(
                    original_forward, router_logits[lo:hi], keep_vec, top_k,
                    demand=diagnostic_demand)
                keep[lo:hi] = keep_vec.unsqueeze(0)
                _record_telemetry(handle, B=int(shortlist.numel()),
                                  n_anchor=n_anchor, T=n, beta=handle.cfg.beta,
                                  layer_id=layer_id)
            elif handle.cfg.method in ("count_topb", "masstk_topb"):
                b_fixed = min(int(handle.cfg.uniform_b), E)
                buf_demand = torch.empty(
                    E, dtype=torch.float32, device=router_logits.device
                )
                buf_keep = torch.empty(
                    E, dtype=torch.bool, device=router_logits.device
                )
                if handle.cfg.method == "count_topb":
                    keep_vec = count_topb_keep(
                        router_logits[lo:hi], top_k=top_k, b=b_fixed,
                        votes_buffer=buf_demand, keep_buffer=buf_keep,
                    )
                else:
                    keep_vec = masstk_topb_keep(
                        router_logits[lo:hi], top_k=top_k, b=b_fixed,
                        mass_buffer=buf_demand, keep_buffer=buf_keep,
                        renorm=bool(handle.cfg.mass_renorm),
                    )
                if direct_topk:
                    if handle._masked_topk_softmax_from_keep is None:
                        raise RuntimeError(
                            "moe_budget: direct topk requires Triton selector"
                        )
                    handle._masked_topk_softmax_from_keep(
                        router_logits[lo:hi],
                        keep_vec,
                        top_k=top_k,
                        topk_weights_buffer=topk_weights[lo:hi],
                        topk_ids_buffer=topk_ids[lo:hi],
                    )
                else:
                    keep[lo:hi] = keep_vec.unsqueeze(0)
                if handle.telemetry is not None:
                    _record_telemetry(
                        handle, B=b_fixed, n_anchor=0, T=n,
                        beta=None, layer_id=layer_id,
                    )
            else:
                raise ValueError(
                    f"unsupported moe_budget method in forward_patch path: "
                    f"{handle.cfg.method!r}"
                )
        if direct_topk:
            return _standard_topk_output(topk_weights, topk_ids, router_logits)
        masked = router_logits.masked_fill(~keep, float("-inf"))
        return original_forward(hidden_states, masked, *args, **kwargs)
    return wrapped


def _moe_block_classes():
    """Supported sglang MoE block classes — ALL route through the same TopK seam
    (`mlp.topk(hidden_states, router_logits)`)."""
    classes = []
    from sglang.srt.models.qwen3_moe import Qwen3MoeSparseMoeBlock
    classes.append(Qwen3MoeSparseMoeBlock)
    try:
        from sglang.srt.models.olmoe import OlmoeSparseMoeBlock
        classes.append(OlmoeSparseMoeBlock)
    except ImportError:
        pass
    try:
        # gpt-oss: same TopK seam (`mlp.topk(router_input, router_logits)`),
        # TopK(renormalize=True) like Qwen3 -> -inf logit mask is bit-equivalent
        # to the prob-space reference (NOT the OLMoE renorm=False prob-space case);
        # router is full-precision TinyGemmLinear so masking router logits is clean
        # regardless of the MXFP4 experts.
        from sglang.srt.models.gpt_oss import GptOssSparseMoeBlock
        classes.append(GptOssSparseMoeBlock)
    except ImportError:
        pass
    return tuple(classes)


def _attach_topk_module(handle: SglangBudgetHandle, topk_mod) -> None:
    top_k = int(topk_mod.topk_config.top_k)
    if handle.integration_mode == "native_topk":
        if not hasattr(topk_mod, "_forward_method"):
            raise RuntimeError(
                "native_topk integration requires SGLang MultiPlatformOp TopK "
                "with a _forward_method dispatch slot")
        orig = topk_mod._forward_method
        handle._originals[topk_mod] = ("_forward_method", orig)
        topk_mod._forward_method = _make_topk_wrapper(
            handle, orig, top_k, topk_mod.topk_config)
    else:
        orig = topk_mod.forward
        handle._originals[topk_mod] = ("forward", orig)
        topk_mod.forward = _make_topk_wrapper(
            handle, orig, top_k, topk_mod.topk_config)


_DEBUG_ATTACH_LEVELS = ("subclass_only", "no_topk_wrap", "no_forward_override",
                        "pure_delegate")


def _debug_attach_level() -> str:
    lvl = os.environ.get("MOE_BUDGET_DEBUG_ATTACH", "")
    if lvl and lvl not in _DEBUG_ATTACH_LEVELS:
        raise ValueError(
            f"MOE_BUDGET_DEBUG_ATTACH must be one of {_DEBUG_ATTACH_LEVELS}")
    return lvl


def attach_topk_wrappers(model, cfg: BudgetConfig, mode: str = "fast",
                         telemetry_path: Optional[str] = None,
                         selector_backend: str = "pytorch",
                         triton_variant: str = "threshold",
                         topk_path: str = "mask",
                         precompute_mode: str = "inline",
                         integration_mode: str = "forward_patch",
                         graph_safe: bool = False,
                         selector_verify_path: Optional[str] = None,
                         ) -> SglangBudgetHandle:
    block_classes = _moe_block_classes()
    handle = SglangBudgetHandle(
        model, cfg, mode,
        selector_backend=selector_backend,
        triton_variant=triton_variant,
        topk_path=topk_path,
        precompute_mode=precompute_mode,
        integration_mode=integration_mode,
        graph_safe=graph_safe,
        selector_verify_path=selector_verify_path)
    handle.telemetry_path = telemetry_path
    if cfg.method == "off":
        return handle
    if _debug_attach_level() == "no_topk_wrap":
        print("[moe_budget/sglang] DEBUG_ATTACH=no_topk_wrap: topk modules "
              "left untouched", flush=True)
        return handle
    if _debug_attach_level() == "pure_delegate":
        # absolutely minimal instance-forward: no handle reads, no branches -
        # isolates "any python .forward on TopK" from our wrapper's logic
        def _mk_pure(orig):
            def _pure_delegate(hidden_states, router_logits, *args, **kwargs):
                return orig(hidden_states, router_logits, *args, **kwargs)
            return _pure_delegate
        n_wrapped = 0
        for layer in model.model.layers:
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, block_classes):
                mlp.topk.forward = _mk_pure(mlp.topk.forward)
                n_wrapped += 1
        print(f"[moe_budget/sglang] DEBUG_ATTACH=pure_delegate: "
              f"{n_wrapped} topk modules wrapped with bare delegation",
              flush=True)
        return handle
    for layer_id, layer in enumerate(model.model.layers):
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, block_classes):
            topk_mod = mlp.topk
            object.__setattr__(topk_mod, "_acceptmoe_layer_id", int(layer_id))
            # sibling FusedMoE ref so residency source='slot_cache' can read
            # the REAL expert_offload slot state at substitution time.
            # MUST bypass nn.Module.__setattr__: assigning a Module attribute
            # REGISTERS it as a submodule, duplicating FusedMoE in the module
            # tree - named_parameters() then canonicalizes the experts params
            # under ...topk._acceptmoe_experts_ref.* and name-based weight
            # loading misses them entirely (random experts, garbage outputs;
            # accidental duplicate ownership during checkpoint loading).
            experts = getattr(mlp, "experts", None)
            if experts is not None:
                object.__setattr__(topk_mod, "_acceptmoe_experts_ref", experts)
            _attach_topk_module(handle, topk_mod)
    if not handle._originals:
        raise RuntimeError(
            f"no supported MoE block found (looked for "
            f"{[c.__name__ for c in block_classes]}) — wrong model?")
    return handle


def _debug_skip_positions() -> bool:
    return _debug_attach_level() == "no_forward_override"


# --------------------------------------------------------------------------- #
# budgeted model subclass (ModelRegistry override target)
# --------------------------------------------------------------------------- #
def _make_budgeted_subclass(base_cls):
    class Budgeted(base_cls):
        def __init__(self, config, quant_config=None, prefix: str = ""):
            super().__init__(config, quant_config=quant_config, prefix=prefix)
            raw = getattr(config, "moe_budget", None)
            self._budget_handle: Optional[SglangBudgetHandle] = None
            if raw and _debug_attach_level() == "subclass_only":
                print("[moe_budget/sglang] ATTACHED DEBUG_ATTACH="
                      "subclass_only: Budgeted class registered, no handle, "
                      "no hooks", flush=True)
            elif raw and raw.get("method", "off") != "off":
                cfg = budget_config_from_raw(raw)
                graph_safe = bool(raw.get("graph_safe", False))
                integration_mode = raw.get(
                    "integration_mode",
                    "native_topk" if graph_safe else "forward_patch",
                )
                self._budget_handle = attach_topk_wrappers(
                    self, cfg, mode=raw.get("mode", "fast"),
                    telemetry_path=raw.get("telemetry_path"),
                    selector_backend=raw.get("selector_backend", "pytorch"),
                    triton_variant=raw.get("triton_variant", "threshold"),
                    topk_path=raw.get("topk_path", "mask"),
                    precompute_mode=raw.get("precompute_mode", "inline"),
                    integration_mode=integration_mode,
                    graph_safe=graph_safe,
                    selector_verify_path=raw.get("selector_verify_path"))
                _dbg = _debug_attach_level()
                if _dbg:
                    print(f"[moe_budget/sglang] DEBUG_ATTACH={_dbg} active",
                          flush=True)
                print(f"[moe_budget/sglang] ATTACHED method={cfg.method} "
                      f"rule={cfg.auto_b_rule} uniform_b={cfg.uniform_b} "
                      f"selector={self._budget_handle.selector_backend} "
                      f"triton_variant={self._budget_handle.triton_variant} "
                      f"topk_path={self._budget_handle.topk_path} "
                      f"demand_score_mode={self._budget_handle.cfg.demand_score_mode} "
                      f"precompute={self._budget_handle.precompute_mode} "
                      f"integration={self._budget_handle.integration_mode} "
                      f"graph_safe={self._budget_handle.graph_safe} "
                      f"mode={raw.get('mode', 'fast')} "
                      f"({len(self._budget_handle._originals)} MoE layers)",
                      flush=True)

        @torch.no_grad()
        def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
            h = self._budget_handle
            if h is not None and _debug_skip_positions():
                h = None  # leave hooks dormant: wrapper sees positions=None
            if h is not None:
                if h.graph_safe:
                    n = eagle_verify_block_n(forward_batch)
                    if n is None:
                        h.set_positions_from_absolute_bs1(None, None, None)
                    else:
                        h.set_positions_from_absolute_bs1(
                            forward_batch.positions,
                            forward_batch.seq_lens,
                            n,
                        )
                else:
                    depth, n = eagle_tree_positions(forward_batch)
                    h.set_positions(depth, n)
            try:
                return super().forward(input_ids, positions, forward_batch,
                                       *args, **kwargs)
            finally:
                if h is not None:
                    h.set_positions(None)

    Budgeted.__name__ = f"Budgeted{base_cls.__name__}"
    Budgeted.__qualname__ = Budgeted.__name__
    return Budgeted


def _build_budgeted_classes() -> dict:
    out = {}
    from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
    out["Qwen3MoeForCausalLM"] = _make_budgeted_subclass(Qwen3MoeForCausalLM)
    try:
        from sglang.srt.models.olmoe import OlmoeForCausalLM
        out["OlmoeForCausalLM"] = _make_budgeted_subclass(OlmoeForCausalLM)
    except ImportError:
        pass
    try:
        from sglang.srt.models.gpt_oss import GptOssForCausalLM
        out["GptOssForCausalLM"] = _make_budgeted_subclass(GptOssForCausalLM)
    except ImportError:
        pass
    return out


# --------------------------------------------------------------------------- #
# scheduler-child entry point (pickled by reference under spawn)
# --------------------------------------------------------------------------- #
_SCHEDULER_PARAMS = ["server_args", "port_args", "gpu_id", "tp_rank",
                     "attn_cp_rank", "moe_dp_rank", "moe_ep_rank", "pp_rank",
                     "dp_rank", "pipe_writer"]
_SUPPORTED_SGLANG_PREFIXES = ("0.5.12", "0.5.13")


def _guard_sglang_version(version: str) -> None:
    if not version.startswith(_SUPPORTED_SGLANG_PREFIXES):
        raise RuntimeError(
            "moe_budget/sglang: built+verified against sglang 0.5.12.x and "
            f"0.5.13.x, found "
            f"{version} — re-verify the scheduler entry + TopK seams before "
            f"lifting this gate")


def _guard_scheduler_signature(fn) -> None:
    import inspect
    actual = list(inspect.signature(fn).parameters)
    if actual != _SCHEDULER_PARAMS:
        raise RuntimeError(
            f"moe_budget/sglang: run_scheduler_process signature drifted (got "
            f"{actual}) — update this wrapper before delegating")


# --------------------------------------------------------------------------- #
# Accept-rate observer (SGLang-side AR calibration on the EAGLE verify tree).
# Mirrors the offline accept-rate calibrator's HF TreeAcceptObserver so the
# depth-keyed rates are comparable across backends:
#   * proposed[d] += 1 for every tree node at RELATIVE depth d
#     (d = positions - seq_len, root 0 — the SAME coordinate the budget selector
#      keys on; see eagle_tree_positions / live-confirm [0,1,1,1,1,2,2,2]);
#   * the accepted path is a single chain root->...->leaf (exactly one node per
#     depth), so accepted[d] += 1 for d in 0..accept_len-1, where accept_len =
#     num_correct_drafts + 1 (root + accepted drafts). This is kernel-index
#     agnostic and equals HF's `retrieve_indices[best, :acc_len+1]` count.
# Installed ONLY when MOE_AR_OBSERVE_PATH is set (orthogonal to the budget
# method, so AR is measured with method=off = natural / unbudgeted acceptance).
# Dumps RAW per-depth counts (atomic, periodic, SIGTERM-surviving — same pattern
# as the telemetry sidecar); the driver post-processes into rates + _metadata.
# --------------------------------------------------------------------------- #
class _AcceptRateObserver:
    def __init__(self, out_path: str, tree_cfg: dict, flush_every: int = 20):
        from collections import Counter
        self.out_path = out_path
        self.tree_cfg = tree_cfg
        self.flush_every = max(1, int(flush_every))
        self.proposed: "Counter[int]" = Counter()
        self.accepted: "Counter[int]" = Counter()
        self.steps = 0
        self.accept_lengths: list = []

    def record(self, positions, seq_lens, n, accept_lens) -> None:
        pos = positions.detach().to("cpu", torch.long).view(-1)
        seq = seq_lens.detach().to("cpu", torch.long).view(-1)
        al = accept_lens.detach().to("cpu", torch.long).view(-1)
        bs = seq.numel()
        if bs == 0 or n <= 0 or pos.numel() != bs * n or al.numel() != bs:
            return
        depth = pos.view(bs, n) - seq.view(bs, 1)         # (bs, n) relative depth
        for d in depth.reshape(-1).tolist():
            self.proposed[int(d)] += 1
        for i in range(bs):
            L = int(al[i].item())                          # root + accepted drafts
            if L < 1:
                continue
            for d in range(L):                             # depths 0..L-1
                self.accepted[d] += 1
            self.accept_lengths.append(L)
            self.steps += 1
        if self.steps % self.flush_every == 0:
            self.dump()

    def dump(self) -> None:
        import json
        import os
        import tempfile
        al = self.accept_lengths
        payload = {
            "proposed_by_depth": {str(k): self.proposed[k]
                                  for k in sorted(self.proposed)},
            "accepted_by_depth": {str(k): self.accepted[k]
                                  for k in sorted(self.accepted)},
            "verify_steps": self.steps,
            "accept_length": {
                "mean": (sum(al) / len(al)) if al else None,
                "min": min(al) if al else None,
                "max": max(al) if al else None,
                "n": len(al),
            },
            "tree_config": self.tree_cfg,
        }
        d = os.path.dirname(self.out_path) or "."
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".ar_")
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, self.out_path)


_AR_INSTALLED = False  # module-level idempotency guard (one observer per child)


def maybe_install_ar_observer(server_args, tp_rank: int = 0, dp_rank: int = 0):
    """Install the EAGLE verify-tree accept-rate observer in the scheduler child
    when MOE_AR_OBSERVE_PATH is set. Patches EagleVerifyInput.sample — the single
    call that holds BOTH the proposed tree positions (self.positions) and the
    accept length. Never raises into inference: any error disables AR but leaves
    serving intact.

    Rank-gated to (tp_rank==0, dp_rank==0): TP ranks see IDENTICAL accept
    decisions (tensor-parallel shards of one model on the same tokens), so a
    single observer avoids double-counting; DP>1 (different requests per rank)
    would need per-rank files + aggregation, which our bs=1/tp=1/dp=1 regime does
    not use. Idempotent: re-entry does not stack wrappers.
    """
    global _AR_INSTALLED
    import os
    path = os.environ.get("MOE_AR_OBSERVE_PATH")
    if not path:
        return None
    # sglang passes None for ranks in single-GPU mode; treat None as rank 0.
    if int(tp_rank or 0) != 0 or int(dp_rank or 0) != 0:
        print(f"[moe_budget/ar] skip observer on tp_rank={tp_rank} "
              f"dp_rank={dp_rank} (only rank 0 observes; DP>1 unsupported)",
              flush=True)
        return None
    if _AR_INSTALLED:
        print("[moe_budget/ar] observer already installed; skip re-install",
              flush=True)
        return None
    try:
        from sglang.srt.speculative.eagle_info import EagleVerifyInput
    except Exception as e:  # pragma: no cover - version guard
        print(f"[moe_budget/ar] disabled: cannot import EagleVerifyInput ({e})",
              flush=True)
        return None
    tree_cfg = {
        "algorithm": "EAGLE3",
        "num_steps": int(getattr(server_args, "speculative_num_steps", -1) or -1),
        "eagle_topk": int(getattr(server_args, "speculative_eagle_topk", -1) or -1),
        "num_draft_tokens": int(
            getattr(server_args, "speculative_num_draft_tokens", -1) or -1),
    }
    obs = _AcceptRateObserver(
        path, tree_cfg,
        flush_every=int(os.environ.get("MOE_AR_FLUSH_EVERY", "20")))
    orig_sample = EagleVerifyInput.sample
    if getattr(orig_sample, "_ar_wrapped", False):
        print("[moe_budget/ar] sample already wrapped; skip", flush=True)
        return None
    # SGLang 0.5.12 verifies through EagleVerifyInput.verify (its `sample` is no
    # longer on the Spec-V1 path), so the observer wraps verify as well. A verify
    # that internally calls sample records once, from the verify wrapper.
    in_verify = {"active": False}

    def sample_with_ar(self, batch, logits_output, vocab_mask=None):
        out = orig_sample(self, batch, logits_output, vocab_mask)
        if in_verify["active"]:
            return out
        try:
            _, accept_lens, _ = out
            pos = getattr(self, "positions", None)
            if (pos is not None and accept_lens is not None
                    and accept_lens.numel() > 0):
                obs.record(pos, batch.seq_lens, int(self.draft_token_num),
                           accept_lens)
        except Exception:
            pass  # telemetry must never break inference
        return out

    sample_with_ar._ar_wrapped = True
    EagleVerifyInput.sample = sample_with_ar
    orig_verify = getattr(EagleVerifyInput, "verify", None)
    if orig_verify is not None:
        def verify_with_ar(self, batch, *args, **kwargs):
            try:
                pos = getattr(self, "positions", None)
                pos = pos.clone() if pos is not None else None
                seq = batch.seq_lens.clone()
            except Exception:
                pos = seq = None
            in_verify["active"] = True
            try:
                out = orig_verify(self, batch, *args, **kwargs)
            finally:
                in_verify["active"] = False
            try:
                correct = getattr(out, "num_correct_drafts_per_req_cpu", None)
                if pos is not None and seq is not None and correct:
                    lens = torch.tensor(
                        [int(c) + 1 for c in correct], dtype=torch.long
                    )
                    obs.record(pos, seq, int(self.draft_token_num), lens)
            except Exception:
                pass  # telemetry must never break inference
            return out

        verify_with_ar._ar_wrapped = True
        EagleVerifyInput.verify = verify_with_ar
    _AR_INSTALLED = True
    # Guarantee an exact final dump on normal interpreter exit (the periodic
    # flush only covers up to flush_every-stale; the driver also defaults
    # flush_every=1 for exactness). atexit is best-effort and never raises.
    import atexit

    def _safe_dump():
        try:
            obs.dump()
        except Exception:
            pass

    atexit.register(_safe_dump)
    print(f"[moe_budget/ar] observer installed -> {path} (tree {tree_cfg}, "
          f"flush_every={obs.flush_every})", flush=True)
    return obs


def run_scheduler_process(server_args, port_args, gpu_id, tp_rank, attn_cp_rank,
                          moe_dp_rank, moe_ep_rank, pp_rank, dp_rank,
                          pipe_writer):
    """Drop-in for sglang.srt.managers.scheduler.run_scheduler_process
    (v0.5.12/v0.5.13 10-arg signature) — registers the budgeted model class in the
    scheduler child, then delegates to the original."""
    import sglang

    _guard_sglang_version(sglang.__version__)
    from sglang.srt.managers.scheduler import run_scheduler_process as _orig
    _guard_scheduler_signature(_orig)

    import json
    raw_override = json.loads(
        getattr(server_args, "json_model_override_args", "{}") or "{}")
    raw_budget = (
        raw_override.get("moe_budget")
        if isinstance(raw_override, dict) else None)
    source_native = bool(
        raw_budget
        and raw_budget.get("integration_mode") == "source_native")
    needs_budget_model = bool(
        raw_budget and raw_budget.get("method", "off") != "off"
        and not source_native)
    if needs_budget_model:
        from sglang.srt.models.registry import ModelRegistry
        overrides = _build_budgeted_classes()
        ModelRegistry.models.update(overrides)
        print("[moe_budget/sglang] ModelRegistry override installed in "
              f"scheduler child (tp_rank={tp_rank}; {sorted(overrides)})",
              flush=True)
        from . import physical_residency
        physical_residency.initialize(
            type("_Cfg", (), {"method": raw_budget.get("method", "off")})()
        )
    elif source_native:
        print("[moe_budget/sglang] source_native integration requested; "
              "using stock ModelRegistry classes "
              f"(tp_rank={tp_rank})", flush=True)
    else:
        print("[moe_budget/sglang] no active moe_budget config; using stock "
              f"ModelRegistry classes (tp_rank={tp_rank})", flush=True)
    maybe_install_ar_observer(server_args, tp_rank=tp_rank, dp_rank=dp_rank)
    _orig(server_args, port_args, gpu_id, tp_rank, attn_cp_rank, moe_dp_rank,
          moe_ep_rank, pp_rank, dp_rank, pipe_writer)
