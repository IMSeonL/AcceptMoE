"""Shared helpers: boot the budgeted sglang EAGLE3 server, wait /health, send
/v1/completions, parse telemetry. Used by the reproduction entry points
(run_speed.py, run_accuracy.py). No parallel scaffolding — just orchestration.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(_HERE))
LAUNCHER = os.path.join(_HERE, "launch_sglang_eagle_server.py")

def _work_home() -> str:
    return os.path.abspath(
        os.environ.get("ACCEPTMOE_WORK_HOME")
        or os.environ.get("SCRATCHDIR")
        or os.environ.get("SCRATCH")
        or os.path.expanduser("~")
    )


WORK_HOME = _work_home()
CACHE_ROOT = os.path.abspath(
    os.environ.get("ACCEPTMOE_CACHE_ROOT", os.path.join(WORK_HOME, ".cache"))
)

DEFAULT_SERVER_PYTHON = os.environ.get(
    "ACCEPTMOE_SGLANG_PYTHON",
    sys.executable,
)
# JIT caches must stay off any quota-limited home; HOME redirect catches the
# ones that ignore XDG_CACHE_HOME (flashinfer, tvm-ffi).
CACHE_ENV = {
    "HOME": os.environ.get("ACCEPTMOE_WORK_HOME", WORK_HOME),
    "TMPDIR": os.environ.get("TMPDIR", os.path.join(CACHE_ROOT, "tmp")),
    "TEMP": os.environ.get("TEMP", os.path.join(CACHE_ROOT, "tmp")),
    "TMP": os.environ.get("TMP", os.path.join(CACHE_ROOT, "tmp")),
    "CUDA_TILE_TEMP_DIR": os.environ.get(
        "CUDA_TILE_TEMP_DIR", os.path.join(CACHE_ROOT, "cuda_tile_tmp")
    ),
    "XDG_CACHE_HOME": os.environ.get("XDG_CACHE_HOME", CACHE_ROOT),
    "FLASHINFER_WORKSPACE_BASE": os.environ.get(
        "FLASHINFER_WORKSPACE_BASE", os.path.join(CACHE_ROOT, "flashinfer")
    ),
    "TRITON_CACHE_DIR": os.environ.get(
        "TRITON_CACHE_DIR", os.path.join(CACHE_ROOT, "triton")
    ),
    "TORCHINDUCTOR_CACHE_DIR": os.environ.get(
        "TORCHINDUCTOR_CACHE_DIR", os.path.join(CACHE_ROOT, "inductor")
    ),
    "TORCH_EXTENSIONS_DIR": os.environ.get(
        "TORCH_EXTENSIONS_DIR", os.path.join(CACHE_ROOT, "torch_extensions")
    ),
    "HF_HOME": os.environ.get("HF_HOME", os.path.join(CACHE_ROOT, "huggingface")),
}


def _ensure_cache_dirs(env: dict[str, str]) -> None:
    for key in (
        "HOME",
        "TMPDIR",
        "CUDA_TILE_TEMP_DIR",
        "XDG_CACHE_HOME",
        "FLASHINFER_WORKSPACE_BASE",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
    ):
        path = env.get(key)
        if path:
            os.makedirs(path, exist_ok=True)


def build_override(method: str, accept_rates_path: str | None, mode: str,
                   telemetry_path: str | None = None,
                   selector_backend: str | None = None,
                   triton_variant: str | None = None,
                   topk_path: str | None = None,
                   precompute_mode: str | None = None,
                   demand_score_mode: str | None = None,
                   integration_mode: str | None = None,
                   graph_safe: bool = False,
                   selector_verify_path: str | None = None,
                   routing_metadata_path: str | None = None,
                   debug_compare_max_cases: int | None = None,
                   analysis_record_natural_union: bool = False,
                   normalize_mode: str | None = None,
                   anchor_depths: tuple[int, ...] | None = None) -> str:
    """Build one paper-method override.

    Supported labels are off, passthrough, count_topb_B, masstk_topb_B,
    aa_fixed_b_B, and ours_effective_rank.
    """
    if method == "off":
        return "{}"
    demand_aware = method.startswith(("ours_", "aa_fixed_b_"))
    budgeted_or_control = demand_aware or method == "passthrough"
    base = {"mode": mode}
    if telemetry_path:
        base["telemetry_path"] = os.path.abspath(telemetry_path)
    if (selector_backend and selector_backend != "pytorch" and demand_aware):
        base["selector_backend"] = selector_backend
    if (triton_variant and selector_backend in ("triton", "triton_verify")
            and demand_aware):
        base["triton_variant"] = triton_variant
    if topk_path and topk_path != "mask" and budgeted_or_control:
        base["topk_path"] = topk_path
    if (precompute_mode and precompute_mode != "inline"
            and budgeted_or_control):
        base["precompute_mode"] = precompute_mode
    if demand_score_mode is not None and demand_aware:
        base["demand_score_mode"] = demand_score_mode
    if normalize_mode is not None and demand_aware:
        base["normalize_mode"] = normalize_mode
    if anchor_depths is not None and demand_aware:
        base["anchor_depths"] = list(anchor_depths)
    if integration_mode:
        base["integration_mode"] = integration_mode
        if integration_mode == "source_native":
            # Source-native EAGLE uses the graph-safe direct TopK contract: graph-safe,
            # Triton threshold selector, direct TopK, inline precompute.
            base.update(
                graph_safe=True,
                selector_backend="triton",
                triton_variant="threshold",
                topk_path="direct",
                precompute_mode="inline",
            )
            if method == "passthrough":
                # Passthrough keeps the stock TopK call; the handle only
                # validates the seam, so no Triton selector is configured.
                base.pop("selector_backend", None)
                base.pop("triton_variant", None)
                base.pop("topk_path", None)
    if graph_safe and budgeted_or_control:
        base["graph_safe"] = True
    if routing_metadata_path is not None:
        if routing_metadata_path not in ("sglang", "direct"):
            raise ValueError("routing_metadata_path must be 'sglang' or 'direct'")
        base["routing_metadata_path"] = routing_metadata_path
    if debug_compare_max_cases is not None:
        base["debug_compare_max_cases"] = int(debug_compare_max_cases)
    if analysis_record_natural_union:
        base["analysis_record_natural_union"] = True
    if (selector_backend == "triton_verify" and method.startswith("ours_")):
        if selector_verify_path:
            base["selector_verify_path"] = os.path.abspath(selector_verify_path)
        elif telemetry_path:
            base["selector_verify_path"] = (
                os.path.abspath(telemetry_path) + ".selector_verify.json")
    elif selector_verify_path:
        base["selector_verify_path"] = os.path.abspath(selector_verify_path)
    if method == "passthrough":
        base.update(method="passthrough")
    elif method.startswith("masstk_topb_"):
        spec = method[len("masstk_topb_"):]          # <B>[_rn]
        renorm = spec.endswith("_rn")
        if renorm:
            spec = spec[: -len("_rn")]
        if not spec.isdigit():
            raise ValueError(
                "masstk_topb method must be masstk_topb_<B>[_rn], "
                f"got {method!r}")
        base.update(method="masstk_topb", uniform_b=int(spec),
                    mass_renorm=renorm)
    elif method.startswith("count_topb_"):
        base.update(method="count_topb",
                    uniform_b=int(method.rsplit("_", 1)[1]))
    elif method.startswith("aa_fixed_b_"):
        if not accept_rates_path:
            raise ValueError("aa_fixed_b_* requires --accept-rates")
        base.update(
            method="aa_fixed_b",
            uniform_b=int(method.rsplit("_", 1)[1]),
            accept_rates_path=os.path.abspath(accept_rates_path),
        )
    elif method.startswith("ours_"):
        if not accept_rates_path:
            raise ValueError("ours_* requires --accept-rates")
        base.update(method="ours", auto_b_rule=method.split("_", 1)[1],
                    accept_rates_path=os.path.abspath(accept_rates_path))
    else:
        raise ValueError(f"unknown method {method!r}")
    return json.dumps({"moe_budget": base})


def boot_server(*, model: str, draft: str, override: str, port: int,
                log_path: str, server_python: str = DEFAULT_SERVER_PYTHON,
                num_steps: int = 3, topk: int = 4, num_draft_tokens: int = 8,
                mem_fraction: float = 0.85, gpu: str = "0",
                disable_cuda_graph: bool = True,
                disable_piecewise_cuda_graph: bool = True,
                disable_overlap_schedule: bool = False,
                speculative: bool = True,
                reasoning_parser: str | None = None,
                random_seed: int | None = None,
                attention_backend: str | None = None,
                request_log_dir: str | None = None,
                chat_template: str | None = None,
                start_new_session: bool = False,
                extra_server_args: list[str] | None = None) -> subprocess.Popen:
    spec_args = ([
        "--speculative-algorithm", "EAGLE3",
        "--speculative-draft-model-path", draft,
        "--speculative-num-steps", str(num_steps),
        "--speculative-eagle-topk", str(topk),
        "--speculative-num-draft-tokens", str(num_draft_tokens),
    ] if speculative else [])
    cmd = [server_python, LAUNCHER,
           "--model-path", model,
           *spec_args,
           "--page-size", "1",
           "--max-running-requests", "1",          # batch=1
           "--mem-fraction-static", str(mem_fraction),
           "--trust-remote-code",
           "--port", str(port),
           "--json-model-override-args", override]
    if random_seed is not None:
        cmd += ["--random-seed", str(random_seed)]
    if attention_backend:
        cmd += ["--attention-backend", attention_backend]
    if request_log_dir:
        cmd += [
            "--log-requests", "--log-requests-level", "3",
            "--log-requests-format", "json",
            "--log-requests-target", os.path.abspath(request_log_dir),
        ]
    if chat_template:
        cmd += ["--chat-template", os.path.abspath(chat_template)]
    if disable_cuda_graph:
        cmd.append("--disable-cuda-graph")
    if disable_piecewise_cuda_graph:
        cmd.append("--disable-piecewise-cuda-graph")
    if disable_overlap_schedule:
        cmd.append("--disable-overlap-schedule")
    if reasoning_parser:
        # harmony/reasoning models (gpt-oss): server-side parser splits the
        # analysis (reasoning) channel from the final-channel `content` so the
        # OpenAI /v1/chat/completions response carries the clean answer for the
        # official lm_eval scorer (channels separated by SGLang's GptOssDetector).
        cmd += ["--reasoning-parser", reasoning_parser]
    if extra_server_args:
        cmd += list(extra_server_args)
    env = dict(os.environ)
    env.update(CACHE_ENV)
    _ensure_cache_dirs(env)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    logf = open(log_path, "w")
    return subprocess.Popen(
        cmd, stdout=logf, stderr=subprocess.STDOUT, env=env,
        start_new_session=start_new_session)


def boot_source_native(*, model: str, draft: str, override: str, port: int,
                       log_path: str,
                       server_python: str = DEFAULT_SERVER_PYTHON,
                       num_steps: int = 3, topk: int = 4,
                       num_draft_tokens: int = 8,
                       mem_fraction: float = 0.85, gpu: str = "0",
                       eager: bool = False,
                       disable_overlap_schedule: bool = False,
                       speculative_adaptive: bool = False,
                       speculative_adaptive_config: str | None = None,
                       reasoning_parser: str | None = None,
                       random_seed: int | None = None,
                       attention_backend: str | None = None,
                       request_log_dir: str | None = None,
                       chat_template: str | None = None) -> subprocess.Popen:
    """Boot STOCK ``sglang.launch_server`` for source-native EAGLE3 budgeting.

    The budget hooks live in the patched sglang source (qwen3_moe.py + topk.py
    import ``moe_budget.sglang_native``), so no scheduler-process override or
    ModelRegistry swap is needed and CUDA graph stays enabled unless ``eager``
    is requested for telemetry/analysis runs.
    """
    cmd = [server_python, "-m", "sglang.launch_server",
           "--model-path", model,
           "--speculative-algorithm", "EAGLE3",
           "--speculative-draft-model-path", draft,
           "--speculative-num-steps", str(num_steps),
           "--speculative-eagle-topk", str(topk),
           "--speculative-num-draft-tokens", str(num_draft_tokens),
           "--page-size", "1",
           "--max-running-requests", "1",          # batch=1
           "--mem-fraction-static", str(mem_fraction),
           "--trust-remote-code",
           "--sampling-defaults", "openai",
           "--host", "127.0.0.1", "--port", str(port),
           "--json-model-override-args", override]
    if random_seed is not None:
        cmd += ["--random-seed", str(random_seed)]
    if attention_backend:
        cmd += ["--attention-backend", attention_backend]
    if request_log_dir:
        cmd += [
            "--log-requests", "--log-requests-level", "3",
            "--log-requests-format", "json",
            "--log-requests-target", os.path.abspath(request_log_dir),
        ]
    if chat_template:
        cmd += ["--chat-template", os.path.abspath(chat_template)]
    if eager:
        cmd += ["--disable-cuda-graph", "--disable-piecewise-cuda-graph"]
    if disable_overlap_schedule:
        cmd.append("--disable-overlap-schedule")
    if speculative_adaptive:
        cmd += ["--speculative-adaptive"]
        if speculative_adaptive_config:
            cmd += ["--speculative-adaptive-config",
                    os.path.abspath(speculative_adaptive_config)]
    if reasoning_parser:
        cmd += ["--reasoning-parser", reasoning_parser]
    env = dict(os.environ)
    env.update(CACHE_ENV)
    _ensure_cache_dirs(env)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    logf = open(log_path, "w")
    return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)


def wait_health(port: int, proc: subprocess.Popen, timeout_s: int | None = None) -> None:
    if timeout_s is None:
        timeout_s = int(os.environ.get("ACCEPTMOE_SERVER_BOOT_TIMEOUT_S", "3600"))
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server died during boot (rc={proc.returncode}) "
                               f"— inspect the server log")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
            return
        except Exception:
            time.sleep(5)
    raise RuntimeError("server boot timeout")


def complete(port: int, prompt: str, max_new_tokens: int = 32,
             temperature: float = 0.0) -> dict:
    """Official /v1/completions call (greedy by default). Returns the raw JSON."""
    body = json.dumps({
        "model": "default", "prompt": prompt,
        "max_tokens": max_new_tokens, "temperature": temperature,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def last_telemetry(log_path: str):
    """Parse the LAST '[moe_budget/sglang] TELEMETRY {...}' line in the log."""
    tel = None
    with open(log_path, errors="replace") as f:
        for line in f:
            if "[moe_budget/sglang] TELEMETRY " in line:
                payload = line.split("TELEMETRY ", 1)[1].strip()
                try:
                    tel = ast.literal_eval(payload)
                except (ValueError, SyntaxError):
                    pass
    return tel


def attached_line(log_path: str) -> str | None:
    with open(log_path, errors="replace") as f:
        for line in f:
            if "[moe_budget/sglang] ATTACHED" in line:
                return line.strip()
    return None


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
