"""Shared fail-closed runtime for AcceptMoE reproduction scripts."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Iterator
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "scripts" / "engine_sglang"
for item in (str(ROOT), str(ENGINE)):
    if item not in sys.path:
        sys.path.insert(0, item)

import _server  # noqa: E402


TREE = {"num_steps": 5, "eagle_topk": 10, "num_draft_tokens": 64}
SEED = 1234
TASKS = ("gsm8k", "math500", "humaneval", "mbpp")
MODEL_LAYOUTS = {
    "instruct": {
        "layers": 48,
        "experts": 128,
        "expert_bytes": 9_437_184,
        "format": "unquantized_bf16",
        "reasoning_parser": None,
    },
    "coder": {
        "layers": 48,
        "experts": 128,
        "expert_bytes": 9_437_184,
        "format": "unquantized_bf16",
        "reasoning_parser": None,
    },
    "gptoss": {
        "layers": 36,
        "experts": 128,
        "expert_bytes": 13_253_760,
        "format": "gptoss_static_mxfp4_sm120_triton_kernels",
        "reasoning_parser": "gpt-oss",
    },
}
PHYSICAL_KV_TOKENS = {
    "instruct": 8192,
    "coder": 8192,
    "gptoss": 4096,
}
PAPER_HARDWARE = {
    "hbm": {
        "name_contains": "RTX PRO 6000 Blackwell",
        "minimum_memory_mib": 95_000,
    },
    "accuracy_hbm": {
        "name_contains": "H200",
        "minimum_memory_mib": 140_000,
    },
    "offload": {
        "name_contains": "RTX 5090",
        "minimum_memory_mib": 31_000,
    },
}
PAPER_METHODS = {
    "vanilla": None,
    "standard": None,
    "count": "count_topb",
    "moespec": "masstk_topb",
    "acceptmoe-fixed": "aa_fixed_b",
    "acceptmoe-no-pruning": "ours_effective_rank",
    "acceptmoe": "ours_effective_rank",
}
PROXY_ENV = (
    "MOE_BUDGET_RESIDENCY_SIM",
    "MOE_BUDGET_ROUTING_TRACE_DIR",
)


def paper_budget(family: str, task: str) -> int:
    if family not in MODEL_LAYOUTS or task not in TASKS:
        raise ValueError(f"unknown model-task pair: {family}/{task}")
    payload = read_json(ROOT / "data/reported/main_accuracy.json")
    key = f"{task}/{family}"
    columns = payload.get("column_order") or []
    budgets = payload.get("expert_budget_b0") or []
    if len(columns) != 12 or len(budgets) != 12 or key not in columns:
        raise RuntimeError("bundled B0 table is incomplete")
    budget = budgets[columns.index(key)]
    if not isinstance(budget, int) or budget <= 0:
        raise RuntimeError(f"invalid bundled B0 for {key}")
    return budget


def resolve_budget(
    *, family: str, task: str, method: str, requested: int | None
) -> int | None:
    fixed = method in ("count", "moespec", "acceptmoe-fixed")
    if not fixed:
        if requested is not None:
            raise ValueError(f"{method} does not accept --budget")
        return None
    expected = paper_budget(family, task)
    if requested is None:
        return expected
    max_experts = int(MODEL_LAYOUTS[family]["experts"])
    if requested <= 0 or requested > max_experts:
        raise ValueError(
            f"--budget for {family}/{task}/{method} must be in [1, {max_experts}], "
            f"got {requested}"
        )
    return int(requested)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def read_json(path: str | Path) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, destination)


@contextlib.contextmanager
def temporary_env(updates: dict[str, str | None]) -> Iterator[None]:
    before = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def reject_proxy_environment() -> None:
    active = sorted(key for key in PROXY_ENV if os.environ.get(key))
    if active:
        raise RuntimeError(
            "proxy, replay, and transport-elided controls are forbidden: "
            + ", ".join(active)
        )


def method_override(
    *,
    method: str,
    accept_rates: str | None,
    budget: int | None,
    source_native: bool,
) -> dict[str, Any]:
    if method not in PAPER_METHODS:
        raise ValueError(f"unknown paper method: {method}")
    internal = PAPER_METHODS[method]
    if internal is None:
        return {}
    if internal in ("count_topb", "masstk_topb", "aa_fixed_b"):
        if budget is None or budget <= 0:
            raise ValueError(f"{method} requires a positive --budget")
        label = {
            "count_topb": f"count_topb_{budget}",
            "masstk_topb": f"masstk_topb_{budget}",
            "aa_fixed_b": f"aa_fixed_b_{budget}",
        }[internal]
    else:
        label = internal
    raw = json.loads(_server.build_override(
        label,
        accept_rates,
        mode="fast",
        selector_backend="triton",
        triton_variant="threshold",
        topk_path="direct" if source_native else "mask",
        precompute_mode="inline",
        demand_score_mode="topk_softmax",
        integration_mode="source_native" if source_native else "forward_patch",
        graph_safe=source_native,
    ))
    budget_raw = raw["moe_budget"]
    budget_raw["normalize_mode"] = "dn_sqrt"
    budget_raw["anchor_depths"] = [0]
    if internal == "masstk_topb":
        budget_raw["mass_renorm"] = False
    return raw


def physical_configuration(
    *,
    family: str,
    method: str,
    accept_rates: str | None,
    budget: int | None,
    capacity: int,
    stats_path: Path,
    stats_mode: str,
    master_device: str = "cpu",
) -> tuple[str, dict[str, str | None]]:
    if master_device not in ("cpu", "cuda"):
        raise ValueError(f"unsupported master_device: {master_device!r}")
    if master_device == "cuda" and family != "gptoss":
        raise ValueError(
            "transport-elided master_device='cuda' is supported for packed GPT-OSS only"
        )
    if method in ("count", "moespec", "acceptmoe-fixed"):
        raise ValueError(
            "the paper's physical-offload rows use vanilla, standard, "
            "AcceptMoE without pruning, or AcceptMoE"
        )
    layout = MODEL_LAYOUTS[family]
    override = method_override(
        method=method,
        accept_rates=accept_rates,
        budget=budget,
        source_native=False,
    )
    override["expert_offload"] = {
        "capacity": int(capacity),
        "stats_path": str(stats_path.resolve()),
        "dump_every": 1_000_000_000,
        "expected_layers": int(layout["layers"]),
        "load_time": True,
        "master_device": master_device,
        "stats_mode": stats_mode,
        "snapshot_control": True,
    }
    env: dict[str, str | None] = {
        "ACCEPTMOE_PHYSICAL_RESIDENCY": None,
        "MOE_BUDGET_RESIDENCY_SIM": None,
        "MOE_BUDGET_ROUTING_TRACE_DIR": None,
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
    }
    if method == "acceptmoe":
        env["ACCEPTMOE_PHYSICAL_RESIDENCY"] = json.dumps({
            "capacity": int(capacity),
            "max_swap": int(layout["experts"]),
            "rank": "demand",
            "rule": "mass",
            "source": "slot_cache",
        }, sort_keys=True)
    return json.dumps(override, sort_keys=True), env


def shadow_offload_configuration(
    *,
    family: str,
    method: str,
    accept_rates: str | None,
    budget: int | None,
    capacity: int,
) -> tuple[str, dict[str, str | None]]:
    """Build an HBM-resident dry-cache LRU configuration for accuracy evaluation only."""
    if method not in ("standard", "acceptmoe", "acceptmoe-no-pruning"):
        raise ValueError(
            "shadow offload accuracy supports 'standard', 'acceptmoe', and "
            "'acceptmoe-no-pruning'"
        )
    layout = MODEL_LAYOUTS[family]
    override = method_override(
        method=method,
        accept_rates=accept_rates,
        budget=budget,
        source_native=False,
    )
    env: dict[str, str | None] = {
        "ACCEPTMOE_PHYSICAL_RESIDENCY": None,
        "MOE_BUDGET_RESIDENCY_SIM": None,
        "MOE_BUDGET_ROUTING_TRACE_DIR": None,
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
    }
    if method == "acceptmoe":
        env["ACCEPTMOE_PHYSICAL_RESIDENCY"] = json.dumps({
            "capacity": int(capacity),
            "max_swap": int(layout["experts"]),
            "rank": "demand",
            "rule": "mass",
            "source": "shadow",
        }, sort_keys=True)
    return json.dumps(override, sort_keys=True), env


def extra_server_args(
    family: str,
    max_total_tokens: int | None,
    chat_template: str | None = None,
) -> list[str]:
    args = [
        "--tp-size", "1",
        "--ep-size", "1",
        "--log-level", "warning",
        "--log-level-http", "warning",
        "--decode-log-interval", "1000000000",
    ]
    if max_total_tokens is not None:
        args += ["--max-total-tokens", str(max_total_tokens)]
    if chat_template is not None:
        path = Path(chat_template).resolve()
        if not path.is_file():
            raise ValueError(f"missing frozen chat template: {path}")
        args += ["--chat-template", str(path)]
    if family == "gptoss":
        args += [
            "--moe-runner-backend", "triton_kernel",
            "--speculative-moe-runner-backend", "triton_kernel",
        ]
    return args


def boot_physical(
    *,
    family: str,
    method: str,
    model: str,
    draft: str,
    accept_rates: str | None,
    budget: int | None,
    capacity: int,
    stats_path: Path,
    stats_mode: str,
    port: int,
    log_path: Path,
    server_python: str,
    gpu: str,
    mem_fraction: float,
    kv_tokens: int | None,
    chat_template: str | None = None,
    master_device: str = "cpu",
    strict_speed_kv: bool = True,
) -> subprocess.Popen:
    expected_kv = PHYSICAL_KV_TOKENS[family]
    if strict_speed_kv and kv_tokens != expected_kv:
        raise ValueError(
            "paper physical-offload speed protocol requires max-total-tokens="
            f"{expected_kv} for {family}"
        )
    if strict_speed_kv and master_device != "cpu":
        raise ValueError(
            "throughput/H2D benchmarks require master_device='cpu' (never 'cuda')"
        )
    override, env = physical_configuration(
        family=family,
        method=method,
        accept_rates=accept_rates,
        budget=budget,
        capacity=capacity,
        stats_path=stats_path,
        stats_mode=stats_mode,
        master_device=master_device,
    )
    _server.LAUNCHER = str(ENGINE / "launch_sglang_eagle_offload_server.py")
    with temporary_env(env):
        return _server.boot_server(
            model=model,
            draft=draft,
            override=override,
            port=port,
            log_path=str(log_path),
            server_python=server_python,
            num_steps=TREE["num_steps"],
            topk=TREE["eagle_topk"],
            num_draft_tokens=TREE["num_draft_tokens"],
            mem_fraction=mem_fraction,
            gpu=gpu,
            disable_cuda_graph=True,
            disable_piecewise_cuda_graph=True,
            disable_overlap_schedule=True,
            speculative=method != "vanilla",
            reasoning_parser=MODEL_LAYOUTS[family]["reasoning_parser"],
            attention_backend="triton" if family == "gptoss" else None,
            random_seed=SEED,
            start_new_session=True,
            extra_server_args=extra_server_args(
                family, kv_tokens, chat_template
            ),
        )


def boot_shadow_offload(
    *,
    family: str,
    method: str,
    model: str,
    draft: str,
    accept_rates: str | None,
    budget: int | None,
    capacity: int,
    port: int,
    log_path: Path,
    server_python: str,
    gpu: str,
    mem_fraction: float,
    kv_tokens: int | None = None,
    chat_template: str | None = None,
) -> subprocess.Popen:
    """Boot eager HBM server with dry-cache LRU residency tracking (accuracy only)."""
    override, env = shadow_offload_configuration(
        family=family,
        method=method,
        accept_rates=accept_rates,
        budget=budget,
        capacity=capacity,
    )
    _server.LAUNCHER = str(ENGINE / "launch_sglang_eagle_server.py")
    with temporary_env(env):
        return _server.boot_server(
            model=model,
            draft=draft,
            override=override,
            port=port,
            log_path=str(log_path),
            server_python=server_python,
            num_steps=TREE["num_steps"],
            topk=TREE["eagle_topk"],
            num_draft_tokens=TREE["num_draft_tokens"],
            mem_fraction=mem_fraction,
            gpu=gpu,
            disable_cuda_graph=True,
            disable_piecewise_cuda_graph=True,
            disable_overlap_schedule=True,
            speculative=True,
            reasoning_parser=MODEL_LAYOUTS[family]["reasoning_parser"],
            attention_backend="triton" if family == "gptoss" else None,
            random_seed=SEED,
            start_new_session=True,
            extra_server_args=extra_server_args(
                family, kv_tokens, chat_template
            ),
        )


def boot_hbm(
    *,
    family: str,
    method: str,
    model: str,
    draft: str,
    accept_rates: str | None,
    budget: int | None,
    port: int,
    log_path: Path,
    server_python: str,
    gpu: str,
    mem_fraction: float,
    kv_tokens: int | None,
    chat_template: str | None = None,
) -> subprocess.Popen:
    if kv_tokens is not None:
        raise ValueError(
            "paper HBM protocol leaves max-total-tokens unset"
        )
    raw = method_override(
        method=method,
        accept_rates=accept_rates,
        budget=budget,
        source_native=True,
    )
    command = [
        server_python, "-m", "sglang.launch_server",
        "--model-path", model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--page-size", "1",
        "--max-running-requests", "1",
        "--mem-fraction-static", str(mem_fraction),
        "--trust-remote-code",
        "--sampling-defaults", "openai",
        "--disable-overlap-schedule",
        "--random-seed", str(SEED),
        *extra_server_args(family, None, chat_template),
    ]
    if method != "vanilla":
        command += [
            "--speculative-algorithm", "EAGLE3",
            "--speculative-draft-model-path", draft,
            "--speculative-num-steps", str(TREE["num_steps"]),
            "--speculative-eagle-topk", str(TREE["eagle_topk"]),
            "--speculative-num-draft-tokens", str(TREE["num_draft_tokens"]),
        ]
    if raw:
        command += ["--json-model-override-args", json.dumps(raw, sort_keys=True)]
    parser = MODEL_LAYOUTS[family]["reasoning_parser"]
    if parser:
        command += ["--reasoning-parser", str(parser), "--attention-backend", "triton"]
    env = dict(os.environ)
    env.update(_server.CACHE_ENV)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"
    env.pop("ACCEPTMOE_PHYSICAL_RESIDENCY", None)
    log_handle = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(
        command,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )


def request_json(
    port: int,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: int = 1200,
) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def generate(port: int, prompt: str, max_new_tokens: int) -> dict[str, Any]:
    started = time.perf_counter()
    response = request_json(
        port,
        "/generate",
        {
            "text": prompt,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": True,
            },
        },
    )
    return {
        "wall_s": time.perf_counter() - started,
        "text": response.get("text", ""),
        "meta": response.get("meta_info") or {},
    }


def wait_for_stats(path: Path, *, min_seq: int = 1, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            value = read_json(path)
            if int(value.get("dump_seq") or 0) >= min_seq:
                return value
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"timed out waiting for physical stats dump seq {min_seq}")


def request_control_snapshot(path: Path, current: dict) -> dict:
    """Request one authenticated, scheduler-owned stats snapshot.

    Physical runs deliberately use the slot cache's control socket instead of
    process signals: SGLang may install the offload patch outside Python's main
    thread, where signal handlers cannot be registered reliably.
    """
    control = current.get("snapshot_control")
    if not isinstance(control, dict):
        raise RuntimeError("physical stats lack snapshot_control metadata")
    if control.get("schema") != 1:
        raise RuntimeError("unsupported snapshot_control schema")
    if control.get("transport") != "unix_abstract":
        raise RuntimeError("unsupported snapshot_control transport")
    address = control.get("address")
    token = control.get("token")
    if not isinstance(address, str) or not address.startswith("\0"):
        raise RuntimeError("snapshot_control address is not abstract AF_UNIX")
    if not isinstance(token, str) or len(token) < 32:
        raise RuntimeError("snapshot_control token is missing")
    expected_pid = int(current["scheduler_pid"])
    if int(control.get("scheduler_pid") or 0) != expected_pid:
        raise RuntimeError("snapshot_control scheduler PID mismatch")

    request = json.dumps(
        {"schema": 1, "command": "snapshot", "token": token},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8") + b"\n"
    chunks: list[bytes] = []
    total = 0
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(30.0)
        client.connect(address)
        client.sendall(request)
        while True:
            chunk = client.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > 65_536:
                raise RuntimeError("snapshot_control response exceeds size limit")
            if b"\n" in chunk:
                break
    raw = b"".join(chunks)
    if b"\n" not in raw:
        raise RuntimeError("snapshot_control response lacks newline terminator")
    message_raw, trailing = raw.split(b"\n", 1)
    if trailing:
        raise RuntimeError("snapshot_control returned multiple responses")
    response = json.loads(message_raw)
    if not response.get("ok"):
        raise RuntimeError(
            "snapshot_control request failed: "
            + str(response.get("error") or "unknown error")
        )
    if response.get("schema") != 1:
        raise RuntimeError("snapshot_control response schema mismatch")
    if int(response.get("scheduler_pid") or 0) != expected_pid:
        raise RuntimeError("snapshot_control response PID mismatch")
    dump_seq = int(response.get("dump_seq") or 0)
    if dump_seq <= int(current.get("dump_seq") or 0):
        raise RuntimeError("snapshot_control did not advance dump_seq")
    snapshot = wait_for_stats(path, min_seq=dump_seq)
    if int(snapshot.get("dump_seq") or 0) != dump_seq:
        raise RuntimeError("snapshot_control returned a non-exact dump sequence")
    expected_sha = str(response.get("stats_sha256") or "")
    actual_sha = sha256_bytes(path.read_bytes())
    if not expected_sha or actual_sha != expected_sha:
        raise RuntimeError("snapshot_control stats checksum mismatch")
    return snapshot


def counter_difference(before: dict, after: dict) -> dict[str, int | float]:
    left = before.get("aggregate") or {}
    right = after.get("aggregate") or {}
    return {
        key: right.get(key, 0) - left.get(key, 0)
        for key in right
    }


def physical_stats_gate(
    *,
    family: str,
    capacity: int,
    final: dict,
    differential: dict,
    require_counters: bool,
) -> dict[str, Any]:
    layout = MODEL_LAYOUTS[family]
    layers = int(layout["layers"])
    experts = int(layout["experts"])
    expert_bytes = int(layout["expert_bytes"])
    weights = final.get("weights") or {}
    memory = final.get("memory") or {}
    aggregate = differential or {}
    checks = {
        "load_time_true": final.get("load_time") is True,
        "capacity_exact": int(final.get("capacity") or 0) == capacity,
        "all_layers_converted": (
            int(final.get("layers") or 0) == layers
            and (final.get("engagement") or {}).get("complete") is True
        ),
        "cpu_masters_only": weights.get("master_devices") == ["cpu"],
        "cpu_masters_complete": weights.get("all_cpu_masters_loaded") is True,
        "cpu_master_bytes_exact": (
            int(weights.get("cpu_master_bytes") or 0)
            == layers * experts * expert_bytes
        ),
        "gpu_slot_bytes_exact": (
            int(weights.get("gpu_slot_bytes") or 0)
            == layers * capacity * expert_bytes
        ),
        "weight_format_exact": weights.get("formats") == [layout["format"]],
        "positive_cuda_peak": int(memory.get("peak_allocated_bytes") or 0) > 0,
    }
    if family == "gptoss":
        checks.update({
            "packed_layout_released": (
                weights.get("all_packed_raw_layouts_released") is True
            ),
            "checkpoint_loaders_retired": (
                int(weights.get("retired_checkpoint_loaders") or 0)
                + int(weights.get("dead_checkpoint_parameters") or 0)
                == layers * 6
            ),
        })
    if require_counters:
        misses = int(aggregate.get("misses") or 0)
        bytes_h2d = int(aggregate.get("bytes_h2d") or 0)
        checks.update({
            "positive_calls": int(aggregate.get("calls") or 0) > 0,
            "positive_misses": misses > 0,
            "positive_h2d_bytes": bytes_h2d > 0,
            "positive_h2d_duration": float(aggregate.get("fetch_h2d_s") or 0) > 0,
            "traffic_identity": bytes_h2d == misses * expert_bytes,
        })
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "counter_scope": "after_warmup_to_after_measured_batch",
        "differential": aggregate,
    }


def load_frozen_prompts(path: str | Path, task: str) -> tuple[list[dict], dict]:
    payload = read_json(path)
    if payload.get("schema") != 1 or not isinstance(payload.get("tasks"), dict):
        raise ValueError("frozen prompt file must use schema=1 and tasks{}")
    if task not in payload["tasks"]:
        raise ValueError(f"frozen prompt file has no task {task!r}")
    task_data = payload["tasks"][task]
    prompts = task_data.get("prompts")
    warmup = task_data.get("warmup")
    if not isinstance(prompts, list) or len(prompts) < 50:
        raise ValueError("frozen prompt task must contain at least 50 prompts")
    if not isinstance(warmup, dict) or int(warmup.get("index", -1)) != 50:
        raise ValueError("frozen prompt task must contain dedicated doc-50 warmup")
    for item in prompts + [warmup]:
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("every frozen prompt must be a nonempty string")
        if item.get("prompt_sha256") != sha256_text(prompt):
            raise ValueError("frozen prompt SHA-256 mismatch")
    return prompts, warmup


def engagement_gate(
    log_path: Path,
    *,
    storage: str,
    method: str,
    offload_mode: str = "physical",
) -> dict:
    text = log_path.read_text(errors="replace")
    checks: dict[str, bool] = {}
    if storage == "offload" and offload_mode in ("physical", "transport-elided"):
        checks["real_slot_cache_attached"] = (
            "[expert_offload] FusedMoE patch installed" in text
        )
    else:
        checks["physical_offload_not_attached"] = (
            "[expert_offload] FusedMoE patch installed" not in text
        )
    if method not in ("vanilla", "standard"):
        marker = (
            "[moe_budget/sglang-eagle-source] ATTACHED"
            if storage == "hbm"
            else "[moe_budget/sglang] ATTACHED"
        )
        checks["selector_attached"] = marker in text
        if storage == "hbm":
            checks["source_native_output_path"] = (
                "[moe_budget/sglang-eagle-source] OUTPUT_PATH" in text
            )
    else:
        checks["selector_not_attached_to_stock_arm"] = not any(
            marker in text
            for marker in (
                "[moe_budget/sglang-eagle-source] ATTACHED",
                "[moe_budget/sglang] ATTACHED",
            )
        )
    if storage == "offload" and method == "acceptmoe":
        expected_src = "source=shadow" if offload_mode == "shadow" else "source=slot_cache"
        checks["residency_attached"] = (
            "[acceptmoe/residency] ATTACHED" in text and expected_src in text
        )
        checks["residency_engaged"] = "[acceptmoe/residency] ENGAGED" in text
    if storage == "offload" and offload_mode == "physical":
        forbidden = (
            "transport-elided",
            "RESIDENCY_SIM",
            "cache replay",
            "master_device=cuda",
            "source=shadow",
        )
        checks["no_proxy_marker"] = not any(word in text for word in forbidden)
    elif storage == "offload" and offload_mode == "transport-elided":
        checks["transport_elided_master_cuda"] = "master_device=cuda" in text
    return {"pass": all(checks.values()), "checks": checks}


def hardware_snapshot(gpu: str) -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
        "--id", str(gpu),
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        return {
            "available": False,
            "error": "nvidia-smi query failed",
        }
    rows = [
        line.strip()
        for line in completed.stdout.splitlines()
        if line.strip()
    ]
    if len(rows) != 1:
        return {
            "available": False,
            "error": "nvidia-smi returned an unexpected row count",
        }
    fields = [part.strip() for part in rows[0].split(",")]
    if len(fields) != 3:
        return {
            "available": False,
            "error": "nvidia-smi returned an unexpected schema",
        }
    try:
        memory_mib = int(fields[1])
    except ValueError:
        return {
            "available": False,
            "error": "nvidia-smi returned invalid memory",
        }
    return {
        "available": True,
        "name": fields[0],
        "memory_mib": memory_mib,
        "compute_capability": fields[2],
    }


def hardware_gate(
    snapshot: dict[str, Any], *, storage: str, formal: bool,
    allow_nonpaper: bool = True,
    strict_hardware: bool = False,
) -> dict[str, Any]:
    expected = PAPER_HARDWARE[storage]
    checks = {
        "gpu_query_available": snapshot.get("available") is True,
        "paper_gpu_name": (
            expected["name_contains"] in str(snapshot.get("name") or "")
        ),
        "paper_gpu_memory": (
            int(snapshot.get("memory_mib") or 0)
            >= int(expected["minimum_memory_mib"])
        ),
    }
    match = all(checks.values())
    strict = formal and (strict_hardware or not allow_nonpaper)
    return {
        "pass": match if strict else checks["gpu_query_available"],
        "paper_hardware_match": match,
        "formal_requires_match": strict,
        "allow_nonpaper": not strict,
        "checks": checks,
        "observed": snapshot,
        "expected": expected,
    }


def stop_process_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=30)
