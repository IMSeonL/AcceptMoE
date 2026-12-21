#!/usr/bin/env python3
"""Run one fresh-server throughput cell from the paper protocol."""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.engine_sglang import _server
from scripts.reproduction import runtime


TASKS = ("gsm8k", "math500", "humaneval", "mbpp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one HBM-resident or real pinned-CPU physical-offload cell. "
            "Each invocation owns one fresh SGLang server."
        )
    )
    parser.add_argument("--storage", choices=("hbm", "offload"), required=True)
    parser.add_argument("--mode", choices=("smoke", "formal", "mechanism"),
                        required=True)
    parser.add_argument("--family", choices=tuple(runtime.MODEL_LAYOUTS), required=True)
    parser.add_argument("--method", choices=tuple(runtime.PAPER_METHODS), required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--accept-rates")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repetition", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--capacity", type=int, default=48)
    parser.add_argument(
        "--n-prompts",
        type=int,
        default=None,
        help="Optional override for prompt count (1..50); stamps custom_subset=true.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Optional override for generated tokens per prompt; stamps custom_subset=true.",
    )
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--port", type=int, default=31070)
    parser.add_argument("--server-python", default=sys.executable)
    parser.add_argument("--mem-fraction", type=float, default=0.85)
    parser.add_argument(
        "--strict-paper-hardware", action="store_true",
        help="fail closed unless running on the exact paper GPU model (and "
             "capacity=48 for non-smoke offload); by default any CUDA GPU and "
             "positive capacity are allowed and stamped in the output JSON",
    )
    parser.add_argument(
        "--allow-nonpaper-gpu", action="store_true",
        help="deprecated no-op (any CUDA GPU is now allowed by default unless "
             "--strict-paper-hardware is set)",
    )
    return parser.parse_args()


def protocol(args: argparse.Namespace) -> tuple[int, int, str | None, bool]:
    if args.mode == "smoke":
        base_n, base_toks, stats_mode = 1, 16, ("full" if args.storage == "offload" else None)
    elif args.mode == "mechanism":
        if args.storage != "offload":
            raise ValueError("mechanism mode is defined only for physical offload")
        base_n, base_toks, stats_mode = 20, 256, "full"
    else:
        base_n = 50 if args.storage == "hbm" else 20
        base_toks = 256
        stats_mode = "minimum" if args.storage == "offload" else None

    custom_subset = False
    n_prompts = base_n
    max_new_tokens = base_toks
    if args.n_prompts is not None:
        if args.n_prompts < 1 or args.n_prompts > 50:
            raise ValueError("--n-prompts must be in [1, 50]")
        n_prompts = int(args.n_prompts)
        if n_prompts != base_n:
            custom_subset = True
    if args.max_new_tokens is not None:
        if args.max_new_tokens < 1:
            raise ValueError("--max-new-tokens must be positive")
        max_new_tokens = int(args.max_new_tokens)
        if max_new_tokens != base_toks:
            custom_subset = True
    return n_prompts, max_new_tokens, stats_mode, custom_subset


def file_sha(path: Path) -> str:
    return runtime.sha256_bytes(path.read_bytes())


def main() -> int:
    args = parse_args()
    runtime.reject_proxy_environment()
    formal = args.mode != "smoke"
    allowed = (
        {"vanilla", "standard", "moespec", "acceptmoe"}
        if args.storage == "hbm"
        else {"vanilla", "standard", "acceptmoe-no-pruning", "acceptmoe"}
    )
    if formal and args.method not in allowed:
        raise SystemExit(
            f"paper {args.storage} speed protocol does not include {args.method}"
        )
    budget = runtime.resolve_budget(
        family=args.family,
        task=args.task,
        method=args.method,
        requested=args.budget,
    )
    output = Path(args.output).resolve()
    log_path = output.with_suffix(output.suffix + ".server.log")
    stats_path = output.with_suffix(output.suffix + ".physical.json")
    for path in (output, log_path, stats_path):
        if path.exists():
            raise SystemExit(f"refusing to overwrite: {path}")
    if args.method in ("acceptmoe", "acceptmoe-no-pruning", "acceptmoe-fixed"):
        if not args.accept_rates:
            raise SystemExit(f"{args.method} requires --accept-rates")
    if args.storage == "offload" and args.capacity <= 0:
        raise SystemExit("--capacity must be positive")
    strict_hw = bool(args.strict_paper_hardware and not args.allow_nonpaper_gpu)
    paper_capacity_match = (
        args.capacity == 48 if args.storage == "offload" else None
    )
    if (
        args.storage == "offload"
        and args.capacity != 48
        and args.mode != "smoke"
        and strict_hw
    ):
        raise SystemExit(
            "strict paper offload protocol requires --capacity 48 "
            "(omit --strict-paper-hardware to benchmark custom capacities)"
        )
    hardware = runtime.hardware_snapshot(args.gpu)
    hardware_gate = runtime.hardware_gate(
        hardware, storage=args.storage, formal=formal,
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
    n_prompts, max_new_tokens, stats_mode, custom_subset = protocol(args)
    if formal and custom_subset:
        print(
            f"warning: custom subset ({n_prompts} prompts x {max_new_tokens} tokens); "
            "stamped custom_subset=true (not paper-protocol-certified)",
            file=sys.stderr,
        )
    prompts, warmup = runtime.load_frozen_prompts(args.prompts, args.task)
    selected = prompts[:n_prompts]
    result = {
        "schema": "acceptmoe.speed_cell.v1",
        "status": "running",
        "protocol": {
            "storage": args.storage,
            "mode": args.mode,
            "family": args.family,
            "method": args.method,
            "task": args.task,
            "repetition": args.repetition,
            "batch_size": 1,
            "tree": runtime.TREE,
            "n_prompts": n_prompts,
            "max_new_tokens": max_new_tokens,
            "custom_subset": custom_subset,
            "ignore_eos": True,
            "warmup": "dedicated official document 50",
            "fresh_server": True,
            "aggregation_across_repetitions": (
                "pooled" if args.storage == "hbm" else "median"
            ),
            "capacity": args.capacity if args.storage == "offload" else None,
            "paper_capacity_match": paper_capacity_match,
            "stats_mode": stats_mode,
            "budget_b0": budget,
            "max_total_tokens": (
                runtime.PHYSICAL_KV_TOKENS[args.family]
                if args.storage == "offload" else None
            ),
            "cuda_graph": args.storage == "hbm",
        },
        "inputs": {
            "prompt_manifest_sha256": file_sha(Path(args.prompts)),
            "model_config_sha256": (
                file_sha(Path(args.model) / "config.json")
                if (Path(args.model) / "config.json").is_file() else None
            ),
            "accept_rates_sha256": (
                file_sha(Path(args.accept_rates)) if args.accept_rates else None
            ),
        },
        "rows": [],
        "hardware": hardware,
        "gates": {"hardware": hardware_gate},
    }
    process = None
    try:
        if args.storage == "offload":
            process = runtime.boot_physical(
                family=args.family,
                method=args.method,
                model=args.model,
                draft=args.draft,
                accept_rates=args.accept_rates,
                budget=budget,
                capacity=args.capacity,
                stats_path=stats_path,
                stats_mode=str(stats_mode),
                port=args.port,
                log_path=log_path,
                server_python=args.server_python,
                gpu=args.gpu,
                mem_fraction=args.mem_fraction,
                kv_tokens=runtime.PHYSICAL_KV_TOKENS[args.family],
            )
        else:
            process = runtime.boot_hbm(
                family=args.family,
                method=args.method,
                model=args.model,
                draft=args.draft,
                accept_rates=args.accept_rates,
                budget=budget,
                port=args.port,
                log_path=log_path,
                server_python=args.server_python,
                gpu=args.gpu,
                mem_fraction=args.mem_fraction,
                kv_tokens=None,
            )
        _server.wait_health(args.port, process)
        warm = runtime.generate(args.port, warmup["prompt"], max_new_tokens)
        warm_tokens = int(warm["meta"].get("completion_tokens") or 0)
        if warm_tokens != max_new_tokens:
            raise RuntimeError(
                f"warmup returned {warm_tokens}, expected {max_new_tokens} tokens"
            )

        warm_stats = None
        if args.storage == "offload":
            initial = runtime.wait_for_stats(stats_path)
            warm_stats = runtime.request_control_snapshot(stats_path, initial)

        rows = []
        for ordinal, item in enumerate(selected):
            generated = runtime.generate(
                args.port, item["prompt"], max_new_tokens
            )
            metadata = generated["meta"]
            completion_tokens = int(metadata.get("completion_tokens") or 0)
            rows.append({
                "ordinal": ordinal,
                "prompt_sha256": item["prompt_sha256"],
                "output_sha256": runtime.sha256_text(generated["text"]),
                "completion_tokens": completion_tokens,
                "spec_verify_ct": int(metadata.get("spec_verify_ct") or 0),
                "wall_s": generated["wall_s"],
            })
        result["rows"] = rows

        physical_gate = None
        if args.storage == "offload":
            final_stats = runtime.request_control_snapshot(
                stats_path, warm_stats
            )
            differential = runtime.counter_difference(warm_stats, final_stats)
            physical_gate = runtime.physical_stats_gate(
                family=args.family,
                capacity=args.capacity,
                final=final_stats,
                differential=differential,
                require_counters=stats_mode == "full",
            )
            result["gates"]["physical_offload"] = physical_gate

        engagement = runtime.engagement_gate(
            log_path, storage=args.storage, method=args.method
        )
        result["gates"]["engagement"] = engagement
        exact_tokens = all(
            row["completion_tokens"] == max_new_tokens for row in rows
        )
        speculative = args.method != "vanilla"
        spec_gate = (
            all(row["spec_verify_ct"] > 0 for row in rows)
            if speculative else
            all(row["spec_verify_ct"] == 0 for row in rows)
        )
        generation_gate = {
            "pass": exact_tokens and spec_gate and len(rows) == n_prompts,
            "checks": {
                "prompt_count_exact": len(rows) == n_prompts,
                "completion_tokens_exact": exact_tokens,
                "speculative_activity_matches_method": spec_gate,
            },
        }
        result["gates"]["generation"] = generation_gate
        total_tokens = sum(row["completion_tokens"] for row in rows)
        total_wall = sum(row["wall_s"] for row in rows)
        result["summary"] = {
            "total_output_tokens": total_tokens,
            "total_request_wall_s": total_wall,
            "output_tokens_per_s": total_tokens / total_wall,
            "mean_request_wall_s": statistics.mean(
                row["wall_s"] for row in rows
            ),
            "accepted_length": (
                total_tokens / sum(row["spec_verify_ct"] for row in rows)
                if speculative and sum(row["spec_verify_ct"] for row in rows)
                else None
            ),
        }
        if physical_gate is not None:
            result["summary"]["physical_evidence"] = {
                "timing_cells": (
                    "structurally validated physical CPU-master execution; "
                    "minimum counters reduce measurement perturbation"
                    if stats_mode == "minimum" else
                    "mechanism counters are a direct positive-H2D witness"
                ),
                "counter_mode": stats_mode,
            }
        passed = generation_gate["pass"] and engagement["pass"]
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
            "type": type(error).__name__,
            "message": str(error),
        }
        runtime.write_json(output, result)
        raise
    finally:
        if process is not None:
            runtime.stop_process_group(process)


if __name__ == "__main__":
    raise SystemExit(main())
