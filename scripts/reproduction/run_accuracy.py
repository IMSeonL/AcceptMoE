#!/usr/bin/env python3
"""Run one fail-closed full-split paper accuracy cell."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.engine_sglang import _server  # noqa: E402
from scripts.engine_sglang.harmony_tasks import sandbox_code_eval  # noqa: E402
from scripts.reproduction import runtime  # noqa: E402


TASK_ROOT = ROOT / "scripts" / "engine_sglang" / "harmony_tasks"
GPTOSS_TEMPLATE = (
    ROOT / "data" / "protocol" / "gptoss_harmony_template_20260724.jinja"
)
GPTOSS_TEMPLATE_SHA256 = (
    "61ddb333559ffd2418642adf4962aef22c5ac34f8544cc291f4c5b723529dadd"
)
EXPECTED_DOCS = {
    "gsm8k": 1319,
    "math500": 500,
    "humaneval": 164,
    "mbpp": 500,
}
TASK_NAMES = {
    "instruct": {
        "gsm8k": ("gsm8k", None, 16384),
        "math500": ("minerva_math500", None, 16384),
        "humaneval": ("humaneval_instruct_chat", TASK_ROOT, 16384),
        "mbpp": ("mbpp_instruct_chat", TASK_ROOT, 16384),
    },
    "coder": {
        "gsm8k": ("gsm8k", None, 16384),
        "math500": ("minerva_math500", None, 16384),
        "humaneval": ("humaneval_instruct_chat", TASK_ROOT, 32768),
        "mbpp": ("mbpp_instruct_chat", TASK_ROOT, 32768),
    },
    "gptoss": {
        "gsm8k": ("gsm8k_harmony", TASK_ROOT, 65536),
        "math500": ("minerva_math500_harmony", TASK_ROOT, 65536),
        "humaneval": ("humaneval_instruct_harmony", TASK_ROOT, 65536),
        "mbpp": ("mbpp_instruct_harmony", TASK_ROOT, 65536),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the frozen Qwen native-chat or GPT-OSS Harmony lm-eval "
            "accuracy protocol. Supports physical CPU-pinned offload as well as "
            "the paper's accuracy-only offload modes (transport-elided packed "
            "MXFP4 for GPT-OSS; HBM dry-cache LRU shadow for Qwen)."
        )
    )
    parser.add_argument("--storage", choices=("hbm", "offload"), required=True)
    parser.add_argument(
        "--offload-mode",
        choices=("physical", "transport-elided", "shadow"),
        default="physical",
        help="offload accuracy execution mode (default: physical CPU-pinned; "
             "transport-elided uses GPU-resident packed masters for GPT-OSS; "
             "shadow uses HBM weights with an in-backend LRU cache tracker)",
    )
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--family", choices=tuple(runtime.MODEL_LAYOUTS), required=True)
    parser.add_argument("--method", choices=tuple(runtime.PAPER_METHODS), required=True)
    parser.add_argument("--task", choices=tuple(EXPECTED_DOCS), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--accept-rates")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--capacity", type=int, default=48)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-gen-toks", type=int, default=None)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--port", type=int, default=31070)
    parser.add_argument("--server-python", default=sys.executable)
    parser.add_argument("--lmeval-python", default=sys.executable)
    parser.add_argument("--mem-fraction", type=float, default=0.85)
    parser.add_argument(
        "--strict-paper-hardware", action="store_true",
        help="fail closed unless running on the exact paper GPU model; by "
             "default any CUDA GPU is allowed and paper_hardware_match is "
             "recorded in the output JSON",
    )
    parser.add_argument(
        "--allow-nonpaper-gpu", action="store_true",
        help="deprecated no-op (any CUDA GPU is now allowed by default unless "
             "--strict-paper-hardware is set)",
    )
    return parser.parse_args()


def find_one(root: Path, pattern: str) -> Path:
    matches = list(root.rglob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"expected one {pattern} under lm-eval output")
    return matches[0]


def scored_doc_count(samples: Path) -> int:
    selected = set()
    with samples.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                selected.add(json.loads(line)["doc_id"])
    return len(selected)


def sandbox_audit_gate(path: Path, expected: int) -> dict:
    rows = []
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    valid_status = all(
        row.get("status") in {"passed", "failed", "timed_out"}
        and row.get("sandbox") == "bubblewrap"
        for row in rows
    )
    return {
        "pass": len(rows) == expected and valid_status,
        "checks": {
            "one_sandbox_execution_per_document": len(rows) == expected,
            "no_sandbox_configuration_or_runtime_errors": valid_status,
        },
        "audited_documents": len(rows),
        "expected_documents": expected,
        "audit_sha256": (
            runtime.sha256_bytes(path.read_bytes()) if path.is_file() else None
        ),
    }


def main() -> int:
    args = parse_args()
    runtime.reject_proxy_environment()
    formal = args.mode == "formal"
    budget = runtime.resolve_budget(
        family=args.family,
        task=args.task,
        method=args.method,
        requested=args.budget,
    )
    if args.method in ("acceptmoe", "acceptmoe-no-pruning", "acceptmoe-fixed"):
        if not args.accept_rates:
            raise SystemExit(f"{args.method} requires --accept-rates")
    if args.storage == "offload" and args.method not in (
        "standard", "acceptmoe", "acceptmoe-no-pruning"
    ):
        raise SystemExit(
            "offload accuracy supports standard, acceptmoe, and "
            "acceptmoe-no-pruning"
        )
    if args.storage == "offload" and args.offload_mode == "transport-elided" and args.family != "gptoss":
        raise SystemExit("--offload-mode transport-elided is supported for gptoss only")
    if args.storage == "offload" and args.capacity <= 0:
        raise SystemExit("--capacity must be positive")

    output = Path(args.output).resolve()
    log_path = output.with_suffix(output.suffix + ".server.log")
    stats_path = output.with_suffix(output.suffix + ".physical.json")
    audit_path = output.with_suffix(output.suffix + ".code-audit.jsonl")
    lmeval_root = output.with_suffix(output.suffix + ".lmeval")
    for path in (output, log_path, stats_path, audit_path, lmeval_root):
        if path.exists():
            raise SystemExit(f"refusing to overwrite: {path}")

    task_name, include_path, default_max_gen = TASK_NAMES[args.family][args.task]
    if args.max_gen_toks is not None:
        max_gen_toks = int(args.max_gen_toks)
    elif (
        args.storage == "offload"
        and args.family == "gptoss"
        and args.offload_mode == "transport-elided"
        and args.capacity >= 32
    ):
        # Matches the paper's 96 GB Blackwell GPT-OSS X=48 accuracy configuration.
        max_gen_toks = 16384
    else:
        max_gen_toks = default_max_gen

    if args.max_total_tokens is not None:
        kv_tokens: int | None = int(args.max_total_tokens)
    elif (
        args.storage == "offload"
        and args.family == "gptoss"
        and args.offload_mode == "transport-elided"
        and args.capacity >= 32
    ):
        kv_tokens = 20480
    else:
        kv_tokens = None

    harmony = args.family == "gptoss"
    code_task = args.task in ("humaneval", "mbpp")
    if harmony:
        actual_template_sha = (
            runtime.sha256_bytes(GPTOSS_TEMPLATE.read_bytes())
            if GPTOSS_TEMPLATE.is_file() else None
        )
        if actual_template_sha != GPTOSS_TEMPLATE_SHA256:
            raise SystemExit("bundled GPT-OSS Harmony template hash mismatch")
    template = str(GPTOSS_TEMPLATE) if harmony else None
    expected = 2 if args.mode == "smoke" else EXPECTED_DOCS[args.task]
    hardware = runtime.hardware_snapshot(args.gpu)
    if args.storage == "hbm" or args.offload_mode == "shadow":
        hw_key = "accuracy_hbm"
    elif args.offload_mode == "transport-elided":
        hw_key = "hbm"  # RTX PRO 6000 Blackwell 96 GB
    else:
        hw_key = "offload"
    strict_hw = bool(args.strict_paper_hardware and not args.allow_nonpaper_gpu)
    hardware_gate = runtime.hardware_gate(
        hardware,
        storage=hw_key,
        formal=formal,
        strict_hardware=strict_hw,
    )
    if formal and not hardware_gate["paper_hardware_match"] and hardware_gate["pass"]:
        print(
            f"note: running on {hardware.get('name') or 'unknown GPU'} "
            f"(paper reference: {hardware_gate['expected']['name_contains']}); "
            "stamped paper_hardware_match=false",
            file=sys.stderr,
        )
    if not hardware_gate["pass"]:
        raise SystemExit("hardware gate failed: " + str(hardware_gate["checks"]))
    sandbox_preflight = sandbox_code_eval.preflight() if code_task else None
    paper_b0 = (
        runtime.paper_budget(args.family, args.task)
        if budget is not None else None
    )

    result = {
        "schema": "acceptmoe.accuracy_cell.v2",
        "status": "running",
        "protocol": {
            "storage": args.storage,
            "offload_mode": args.offload_mode if args.storage == "offload" else None,
            "mode": args.mode,
            "family": args.family,
            "method": args.method,
            "task": args.task,
            "lm_eval_task": task_name,
            "limit": 2 if args.mode == "smoke" else None,
            "full_split_size": EXPECTED_DOCS[args.task],
            "max_gen_toks": max_gen_toks,
            "batch_size": 1,
            "greedy": {
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
            },
            "seeds": [runtime.SEED] * 4,
            "tree": runtime.TREE,
            "budget": budget,
            "paper_b0": paper_b0,
            "matches_paper_b0": (budget == paper_b0) if budget is not None else None,
            "capacity": args.capacity if args.storage == "offload" else None,
            "max_total_tokens": kv_tokens,
            "prompt_protocol": "gptoss_harmony" if harmony else "qwen_chat",
            "reasoning_effort": "medium" if harmony else None,
            "tools": "none" if harmony else None,
            "chat_template_sha256": GPTOSS_TEMPLATE_SHA256 if harmony else None,
            "fresh_server": True,
        },
        "hardware": hardware,
        "gates": {"hardware": hardware_gate},
    }
    if sandbox_preflight is not None:
        result["gates"]["sandbox_preflight"] = sandbox_preflight

    process = None
    try:
        if args.storage == "offload" and args.offload_mode == "shadow":
            process = runtime.boot_shadow_offload(
                family=args.family, method=args.method, model=args.model,
                draft=args.draft, accept_rates=args.accept_rates, budget=budget,
                capacity=args.capacity, port=args.port, log_path=log_path,
                server_python=args.server_python, gpu=args.gpu,
                mem_fraction=args.mem_fraction, kv_tokens=kv_tokens,
                chat_template=template,
            )
        elif args.storage == "offload":
            master_dev = (
                "cuda" if args.offload_mode == "transport-elided" else "cpu"
            )
            process = runtime.boot_physical(
                family=args.family, method=args.method, model=args.model,
                draft=args.draft, accept_rates=args.accept_rates, budget=budget,
                capacity=args.capacity, stats_path=stats_path, stats_mode="full",
                port=args.port, log_path=log_path,
                server_python=args.server_python, gpu=args.gpu,
                mem_fraction=args.mem_fraction,
                kv_tokens=kv_tokens,
                chat_template=template,
                master_device=master_dev,
                strict_speed_kv=False,
            )
        else:
            process = runtime.boot_hbm(
                family=args.family, method=args.method, model=args.model,
                draft=args.draft, accept_rates=args.accept_rates, budget=budget,
                port=args.port, log_path=log_path,
                server_python=args.server_python, gpu=args.gpu,
                mem_fraction=args.mem_fraction, kv_tokens=None,
                chat_template=template,
            )
        _server.wait_health(args.port, process)

        endpoint = "v1/chat/completions" if harmony else "v1/completions"
        lm_model = "local-chat-completions" if harmony else "local-completions"
        model_args = [
            "model=default",
            f"base_url=http://127.0.0.1:{args.port}/{endpoint}",
            "num_concurrent=1",
            "max_retries=3",
            f"seed={runtime.SEED}",
        ]
        if harmony:
            model_args += [
                "tokenizer_backend=none", "tokenized_requests=False",
                "max_length=131072",
            ]
        else:
            model_args += [
                "tokenizer_backend=huggingface", "tokenized_requests=True",
                f"tokenizer={args.model}", "trust_remote_code=True",
                "max_length=262144",
            ]
        gen_kwargs = [
            "temperature=0.0", "top_p=1.0", "top_k=-1", "min_p=0.0",
            "repetition_penalty=1.0", f"max_gen_toks={max_gen_toks}",
        ]
        if harmony:
            gen_kwargs += ["reasoning_effort='medium'", "tool_choice='none'"]
        command = [
            args.lmeval_python, "-m", "lm_eval",
            "--model", lm_model,
            "--model_args", ",".join(model_args),
            "--tasks", task_name,
            "--output_path", str(lmeval_root),
            "--log_samples", "--batch_size", "1",
            "--seed", "1234,1234,1234,1234",
            "--apply_chat_template", "--fewshot_as_multiturn",
            "--gen_kwargs", ",".join(gen_kwargs),
        ]
        if include_path is not None:
            command += ["--include_path", str(include_path)]
        if args.mode == "smoke":
            command += ["--limit", "2"]
        if code_task:
            command += ["--confirm_run_unsafe_code"]

        environment = dict(os.environ)
        environment.update(_server.CACHE_ENV)
        environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get(
            "PYTHONPATH", ""
        )
        if code_task:
            environment["HF_ALLOW_CODE_EVAL"] = "1"
            environment["ACCEPTMOE_CODE_EXECUTION_AUDIT"] = str(audit_path)
        completed = subprocess.run(command, env=environment, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"lm-eval failed with exit code {completed.returncode}")

        results_path = find_one(lmeval_root, "results_*.json")
        samples_path = find_one(lmeval_root, "samples_*.jsonl")
        lm_payload = runtime.read_json(results_path)
        scored = scored_doc_count(samples_path)
        result["metrics"] = lm_payload["results"][task_name]
        accuracy_gate = {
            "pass": scored == expected,
            "checks": {
                "scored_document_count_exact": scored == expected,
                "lm_eval_exit_zero": True,
            },
            "scored_documents": scored,
            "expected_documents": expected,
        }
        result["gates"]["accuracy"] = accuracy_gate
        sandbox_gate = None
        if code_task:
            sandbox_gate = sandbox_audit_gate(audit_path, expected)
            result["gates"]["sandbox_execution"] = sandbox_gate

        physical_gate = None
        if args.storage == "offload" and args.offload_mode == "physical":
            current = runtime.wait_for_stats(stats_path)
            final_stats = runtime.request_control_snapshot(stats_path, current)
            physical_gate = runtime.physical_stats_gate(
                family=args.family, capacity=args.capacity, final=final_stats,
                differential=final_stats.get("aggregate") or {},
                require_counters=True,
            )
            result["gates"]["physical_offload"] = physical_gate
        engagement = runtime.engagement_gate(
            log_path,
            storage=args.storage,
            method=args.method,
            offload_mode=args.offload_mode if args.storage == "offload" else "physical",
        )
        result["gates"]["engagement"] = engagement
        passed = accuracy_gate["pass"] and engagement["pass"]
        if sandbox_gate is not None:
            passed = passed and sandbox_gate["pass"]
        if physical_gate is not None:
            passed = passed and physical_gate["pass"]
        result["status"] = "passed" if passed else "failed"
        runtime.write_json(output, result)
        if not passed:
            raise RuntimeError("one or more fail-closed protocol gates failed")
        return 0
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = {
            "type": type(error).__name__, "message": str(error),
        }
        runtime.write_json(output, result)
        raise
    finally:
        if process is not None:
            runtime.stop_process_group(process)


if __name__ == "__main__":
    raise SystemExit(main())
