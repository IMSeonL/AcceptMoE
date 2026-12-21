#!/usr/bin/env python3
"""Batch runner for Path B: real GPU experiments -> aggregation -> plotting.

Suites:
  quick-compare     Fast single-GPU Standard SD vs. AcceptMoE comparison on one
                    model pair (default: 5 prompts x 256 tokens) with live
                    speedup/H2D summary table and quick_compare.{pdf,png}.
  hbm-speed         Full-residency HBM throughput matrix (Paper Fig. 2).
  offload-speed     Physical CPU-pinned offload throughput matrix (Paper Fig. 3).
  offload-mechanism Physical offload H2D/hit-rate/stall matrix (Table 2 & Fig. 4a,c,d).
  main-accuracy     Full-split accuracy matrix (Paper Table 1).
  budget-sweep      Fixed-budget accuracy sweeps across 5 code pairs (Paper Fig. 4b).

Example (single-GPU quick live comparison):
  python scripts/reproduction/run_experiments.py \\
    --suite quick-compare --storage offload --family instruct \\
    --instruct-model /path/to/Qwen3-30B-A3B-Instruct-2507 \\
    --instruct-draft /path/to/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex \\
    --gpu 0 --capacity 48 \\
    --out-dir outputs/quick_compare --aggregate-and-plot
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.reproduction import aggregate_results, runtime  # noqa: E402


FAMILIES = ("instruct", "coder", "gptoss")
TASKS = ("gsm8k", "math500", "humaneval", "mbpp")
CALIBRATION_PATHS = {
    "instruct": ROOT / "data" / "calibration" / "qwen3_instruct_tree_5_10_64.json",
    "coder": ROOT / "data" / "calibration" / "qwen3_coder_tree_5_10_64.json",
    "gptoss": ROOT / "data" / "calibration" / "gptoss_tree_5_10_64.json",
}
PROMPT_PATHS = {
    "instruct": ROOT / "data" / "prompts" / "qwen_speed_prompts.json",
    "coder": ROOT / "data" / "prompts" / "qwen_speed_prompts.json",
    "gptoss": ROOT / "data" / "prompts" / "gptoss_speed_prompts.json",
}
SUITES = (
    "quick-compare",
    "hbm-speed",
    "offload-speed",
    "offload-mechanism",
    "main-accuracy",
    "budget-sweep",
)
HBM_SPEED_METHODS = ("vanilla", "standard", "acceptmoe")
OFFLOAD_SPEED_METHODS = ("vanilla", "standard", "acceptmoe-no-pruning", "acceptmoe")
MAIN_ACCURACY_ARMS = (
    ("hbm", "physical", "vanilla"),
    ("hbm", "physical", "standard"),
    ("hbm", "physical", "count"),
    ("hbm", "physical", "moespec"),
    ("hbm", "physical", "acceptmoe-fixed"),
    ("hbm", "physical", "acceptmoe"),
    ("offload", "shadow_or_elided", "acceptmoe"),
)
PAIR_LABEL_TO_KEY = {
    "Qwen3-Instruct / HumanEval": ("instruct", "humaneval"),
    "Qwen3-Instruct / MBPP": ("instruct", "mbpp"),
    "Qwen3-Coder / HumanEval": ("coder", "humaneval"),
    "Qwen3-Coder / MBPP": ("coder", "mbpp"),
    "GPT-OSS-120B / HumanEval": ("gptoss", "humaneval"),
}
MIB = float(1024 ** 2)


@dataclass
class Job:
    label: str
    output: Path
    command: list[str]
    kind: str  # "speed" | "accuracy"
    meta: dict[str, Any]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orchestrate formal AcceptMoE GPU experiments, aggregation, and plotting."
    )
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument(
        "--models-manifest",
        type=Path,
        help=(
            "JSON mapping family ('instruct', 'coder', 'gptoss') to "
            "{'model': '/path/to/target', 'draft': '/path/to/eagle3'}."
        ),
    )
    for fam in FAMILIES:
        parser.add_argument(f"--{fam}-model", dest=f"{fam}_model")
        parser.add_argument(f"--{fam}-draft", dest=f"{fam}_draft")

    parser.add_argument(
        "--family",
        choices=FAMILIES,
        help="Single family selector (shorthand for --families in quick-compare).",
    )
    parser.add_argument(
        "--families",
        help="Comma-separated subset of families to run (default: all configured).",
    )
    parser.add_argument(
        "--tasks",
        help="Comma-separated subset of tasks (gsm8k,math500,humaneval,mbpp).",
    )
    parser.add_argument(
        "--repetitions",
        default="1,2,3",
        help="Comma-separated repetition indices for speed suites (default: 1,2,3).",
    )
    parser.add_argument(
        "--storage",
        choices=("offload", "hbm"),
        default="offload",
        help="Storage regime for quick-compare (default: offload).",
    )
    parser.add_argument(
        "--offload-accuracy-mode",
        choices=("auto", "physical", "shadow", "transport-elided"),
        default="auto",
        help=(
            "Offload accuracy mode for main-accuracy suite "
            "(auto = shadow for Qwen3, transport-elided for GPT-OSS)."
        ),
    )
    parser.add_argument(
        "--n-prompts",
        type=int,
        default=None,
        help="Override prompt count (quick-compare defaults to 5).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Override generated token count (quick-compare defaults to 256).",
    )
    parser.add_argument("--capacity", type=int, default=48)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--port", type=int, default=31070)
    parser.add_argument("--mem-fraction", type=float, default=0.85)
    parser.add_argument("--server-python", default=sys.executable)
    parser.add_argument("--lmeval-python", default=sys.executable)
    parser.add_argument(
        "--strict-paper-hardware",
        action="store_true",
        help="Fail closed unless running on the exact paper GPU model.",
    )
    parser.add_argument(
        "--allow-nonpaper-gpu",
        action="store_true",
        help="Deprecated no-op (any CUDA GPU is allowed by default).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Root output directory (default: outputs/reproduced/<suite>).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run cells even if a passed JSON already exists.",
    )
    parser.add_argument(
        "--aggregate-and-plot",
        action="store_true",
        help="Run aggregate_results.py and plot_all_figures.py after finishing jobs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without launching GPU servers.",
    )
    return parser.parse_args(argv)


def resolve_models(args: argparse.Namespace) -> dict[str, dict[str, str]]:
    models: dict[str, dict[str, str]] = {}
    if args.models_manifest is not None:
        raw = json.loads(args.models_manifest.read_text(encoding="utf-8"))
        for fam, entry in raw.items():
            if fam in FAMILIES and entry.get("model") and entry.get("draft"):
                models[fam] = {
                    "model": str(entry["model"]),
                    "draft": str(entry["draft"]),
                }
    for fam in FAMILIES:
        m = getattr(args, f"{fam}_model", None)
        d = getattr(args, f"{fam}_draft", None)
        if m or d:
            if not (m and d):
                raise SystemExit(
                    f"both --{fam}-model and --{fam}-draft must be provided together"
                )
            models[fam] = {"model": str(m), "draft": str(d)}
    return models


def _parse_csv(raw: str | None, valid: tuple[str, ...], default: list[str]) -> list[str]:
    if not raw:
        return default
    items = [part.strip() for part in raw.split(",") if part.strip()]
    bad = [x for x in items if x not in valid]
    if bad:
        raise SystemExit(f"invalid items {bad}; expected subset of {valid}")
    return items


def _speed_cmd(
    *,
    args: argparse.Namespace,
    models: dict[str, dict[str, str]],
    storage: str,
    mode: str,
    family: str,
    method: str,
    task: str,
    repetition: int,
    output: Path,
    n_prompts: int | None = None,
    max_new_tokens: int | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "reproduction" / "run_speed.py"),
        "--storage", storage,
        "--mode", mode,
        "--family", family,
        "--method", method,
        "--task", task,
        "--repetition", str(repetition),
        "--model", models[family]["model"],
        "--draft", models[family]["draft"],
        "--prompts", str(PROMPT_PATHS[family]),
        "--output", str(output),
        "--gpu", str(args.gpu),
        "--port", str(args.port),
        "--server-python", str(args.server_python),
        "--mem-fraction", str(args.mem_fraction),
    ]
    if storage == "offload":
        cmd += ["--capacity", str(args.capacity)]
    if method in ("acceptmoe", "acceptmoe-no-pruning", "acceptmoe-fixed"):
        cmd += ["--accept-rates", str(CALIBRATION_PATHS[family])]
    if n_prompts is not None:
        cmd += ["--n-prompts", str(n_prompts)]
    if max_new_tokens is not None:
        cmd += ["--max-new-tokens", str(max_new_tokens)]
    if args.strict_paper_hardware and not args.allow_nonpaper_gpu:
        cmd += ["--strict-paper-hardware"]
    return cmd


def _accuracy_cmd(
    *,
    args: argparse.Namespace,
    models: dict[str, dict[str, str]],
    storage: str,
    offload_mode: str,
    family: str,
    method: str,
    task: str,
    output: Path,
    budget: int | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "reproduction" / "run_accuracy.py"),
        "--storage", storage,
        "--mode", "formal",
        "--family", family,
        "--method", method,
        "--task", task,
        "--model", models[family]["model"],
        "--draft", models[family]["draft"],
        "--output", str(output),
        "--gpu", str(args.gpu),
        "--port", str(args.port),
        "--server-python", str(args.server_python),
        "--lmeval-python", str(args.lmeval_python),
        "--mem-fraction", str(args.mem_fraction),
    ]
    if storage == "offload":
        cmd += ["--offload-mode", offload_mode, "--capacity", str(args.capacity)]
    if method in ("acceptmoe", "acceptmoe-no-pruning", "acceptmoe-fixed"):
        cmd += ["--accept-rates", str(CALIBRATION_PATHS[family])]
    if budget is not None:
        cmd += ["--budget", str(budget)]
    if args.strict_paper_hardware and not args.allow_nonpaper_gpu:
        cmd += ["--strict-paper-hardware"]
    return cmd


def build_jobs(
    args: argparse.Namespace,
    models: dict[str, dict[str, str]],
    cells_dir: Path,
) -> list[Job]:
    if not models:
        raise SystemExit(
            "No model paths configured. Supply --models-manifest or "
            "--instruct-model/--instruct-draft (etc.)."
        )
    if args.family:
        families = [args.family]
    else:
        default_fams = [f for f in FAMILIES if f in models]
        families = _parse_csv(args.families, FAMILIES, default_fams)

    missing_models = [f for f in families if f not in models]
    if missing_models:
        raise SystemExit(f"Missing model/draft paths for families: {missing_models}")

    jobs: list[Job] = []

    if args.suite == "quick-compare":
        family = families[0]
        tasks = _parse_csv(args.tasks, TASKS, ["humaneval"])
        task = tasks[0]
        n_prompts = int(args.n_prompts if args.n_prompts is not None else 5)
        max_new_tokens = int(args.max_new_tokens if args.max_new_tokens is not None else 256)
        storage = args.storage
        for method in ("standard", "acceptmoe"):
            out_speed = cells_dir / f"quick_{storage}_{family}_{task}_{method}_speed.json"
            jobs.append(Job(
                label=f"quick-compare speed ({storage}/{family}/{task}/{method})",
                output=out_speed,
                command=_speed_cmd(
                    args=args, models=models, storage=storage, mode="formal",
                    family=family, method=method, task=task, repetition=1,
                    output=out_speed, n_prompts=n_prompts,
                    max_new_tokens=max_new_tokens,
                ),
                kind="speed",
                meta={"role": "speed", "storage": storage, "family": family,
                      "task": task, "method": method},
            ))
            if storage == "offload":
                out_mech = cells_dir / f"quick_{storage}_{family}_{task}_{method}_mech.json"
                jobs.append(Job(
                    label=f"quick-compare mechanism ({storage}/{family}/{task}/{method})",
                    output=out_mech,
                    command=_speed_cmd(
                        args=args, models=models, storage=storage, mode="mechanism",
                        family=family, method=method, task=task, repetition=1,
                        output=out_mech, n_prompts=n_prompts,
                        max_new_tokens=max_new_tokens,
                    ),
                    kind="speed",
                    meta={"role": "mechanism", "storage": storage, "family": family,
                          "task": task, "method": method},
                ))
        return jobs

    tasks = _parse_csv(args.tasks, TASKS, list(TASKS))
    reps = [int(x.strip()) for x in args.repetitions.split(",") if x.strip()]
    if any(r not in (1, 2, 3) for r in reps):
        raise SystemExit("--repetitions entries must be in {1, 2, 3}")

    if args.suite == "hbm-speed":
        for rep in reps:
            shift = (rep - 1) % len(HBM_SPEED_METHODS)
            rotated = HBM_SPEED_METHODS[shift:] + HBM_SPEED_METHODS[:shift]
            for family in families:
                for task in tasks:
                    for method in rotated:
                        out = cells_dir / f"hbm_{family}_{task}_{method}_rep{rep}.json"
                        jobs.append(Job(
                            label=f"hbm-speed {family}/{task}/{method} rep={rep}",
                            output=out,
                            command=_speed_cmd(
                                args=args, models=models, storage="hbm", mode="formal",
                                family=family, method=method, task=task, repetition=rep,
                                output=out, n_prompts=args.n_prompts,
                                max_new_tokens=args.max_new_tokens,
                            ),
                            kind="speed",
                            meta={"storage": "hbm", "family": family, "task": task,
                                  "method": method, "rep": rep},
                        ))
    elif args.suite == "offload-speed":
        for rep in reps:
            shift = (rep - 1) % len(OFFLOAD_SPEED_METHODS)
            rotated = OFFLOAD_SPEED_METHODS[shift:] + OFFLOAD_SPEED_METHODS[:shift]
            for family in families:
                for task in tasks:
                    for method in rotated:
                        out = cells_dir / f"offload_{family}_{task}_{method}_rep{rep}.json"
                        jobs.append(Job(
                            label=f"offload-speed {family}/{task}/{method} rep={rep}",
                            output=out,
                            command=_speed_cmd(
                                args=args, models=models, storage="offload", mode="formal",
                                family=family, method=method, task=task, repetition=rep,
                                output=out, n_prompts=args.n_prompts,
                                max_new_tokens=args.max_new_tokens,
                            ),
                            kind="speed",
                            meta={"storage": "offload", "family": family, "task": task,
                                  "method": method, "rep": rep},
                        ))
    elif args.suite == "offload-mechanism":
        for family in families:
            for task in tasks:
                for method in OFFLOAD_SPEED_METHODS:
                    out = cells_dir / f"mech_{family}_{task}_{method}.json"
                    jobs.append(Job(
                        label=f"offload-mechanism {family}/{task}/{method}",
                        output=out,
                        command=_speed_cmd(
                            args=args, models=models, storage="offload", mode="mechanism",
                            family=family, method=method, task=task, repetition=1,
                            output=out, n_prompts=args.n_prompts,
                            max_new_tokens=args.max_new_tokens,
                        ),
                        kind="speed",
                        meta={"storage": "offload", "mode": "mechanism",
                              "family": family, "task": task, "method": method},
                    ))
    elif args.suite == "main-accuracy":
        for family in families:
            for task in tasks:
                for storage, mode_hint, method in MAIN_ACCURACY_ARMS:
                    if storage == "offload":
                        if args.offload_accuracy_mode == "auto":
                            off_mode = "transport-elided" if family == "gptoss" else "shadow"
                        else:
                            off_mode = args.offload_accuracy_mode
                    else:
                        off_mode = "physical"
                    out = cells_dir / f"acc_{storage}_{family}_{task}_{method}.json"
                    jobs.append(Job(
                        label=f"main-accuracy {storage}/{family}/{task}/{method}",
                        output=out,
                        command=_accuracy_cmd(
                            args=args, models=models, storage=storage,
                            offload_mode=off_mode, family=family,
                            method=method, task=task, output=out,
                        ),
                        kind="accuracy",
                        meta={"storage": storage, "family": family, "task": task,
                              "method": method},
                    ))
    elif args.suite == "budget-sweep":
        sweep_spec = runtime.read_json(ROOT / "data" / "reported" / "budget_sweep.json")
        for pair_label, entry in (sweep_spec.get("sweeps") or {}).items():
            if pair_label not in PAIR_LABEL_TO_KEY:
                continue
            family, task = PAIR_LABEL_TO_KEY[pair_label]
            if family not in families or task not in tasks:
                continue
            # Ensure adaptive reference cell is included for the star marker
            out_adapt = cells_dir / f"sweep_{family}_{task}_acceptmoe.json"
            jobs.append(Job(
                label=f"budget-sweep adaptive {family}/{task}",
                output=out_adapt,
                command=_accuracy_cmd(
                    args=args, models=models, storage="hbm", offload_mode="physical",
                    family=family, method="acceptmoe", task=task, output=out_adapt,
                ),
                kind="accuracy",
                meta={"family": family, "task": task, "method": "acceptmoe"},
            ))
            for b_str in sorted((entry.get("points") or {}).keys(), key=int):
                b = int(b_str)
                out_b = cells_dir / f"sweep_{family}_{task}_B{b}.json"
                jobs.append(Job(
                    label=f"budget-sweep {family}/{task} B={b}",
                    output=out_b,
                    command=_accuracy_cmd(
                        args=args, models=models, storage="hbm", offload_mode="physical",
                        family=family, method="acceptmoe-fixed", task=task,
                        output=out_b, budget=b,
                    ),
                    kind="accuracy",
                    meta={"family": family, "task": task, "budget": b},
                ))
    return jobs


def _is_already_passed(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("status") == "passed"
    except Exception:
        return False


def _remove_stale_artifacts(output: Path) -> None:
    import shutil

    for sibling in (
        output,
        output.with_suffix(output.suffix + ".server.log"),
        output.with_suffix(output.suffix + ".physical.json"),
        output.with_suffix(output.suffix + ".code-audit.jsonl"),
        output.with_suffix(output.suffix + ".lmeval"),
    ):
        if sibling.is_dir():
            shutil.rmtree(sibling)
        elif sibling.exists():
            sibling.unlink()


def render_quick_compare(jobs: list[Job], out_dir: Path) -> dict[str, Any]:
    """Print live comparison summary table and plot quick_compare.{pdf,png}."""
    speed_data: dict[str, dict] = {}
    mech_data: dict[str, dict] = {}
    storage = jobs[0].meta["storage"]
    family = jobs[0].meta["family"]
    task = jobs[0].meta["task"]
    for job in jobs:
        payload = json.loads(job.output.read_text(encoding="utf-8"))
        if job.meta["role"] == "speed":
            speed_data[job.meta["method"]] = payload
        else:
            mech_data[job.meta["method"]] = payload

    sd_tps = float(speed_data["standard"]["summary"]["output_tokens_per_s"])
    am_tps = float(speed_data["acceptmoe"]["summary"]["output_tokens_per_s"])
    speedup = am_tps / sd_tps
    sd_tau = speed_data["standard"]["summary"].get("accepted_length")
    am_tau = speed_data["acceptmoe"]["summary"].get("accepted_length")

    summary: dict[str, Any] = {
        "suite": "quick-compare",
        "storage": storage,
        "family": family,
        "task": task,
        "hardware": speed_data["acceptmoe"].get("hardware"),
        "standard": {"output_tokens_per_s": sd_tps, "accepted_length": sd_tau},
        "acceptmoe": {"output_tokens_per_s": am_tps, "accepted_length": am_tau},
        "speedup": speedup,
    }

    print(
        f"\n=== Quick-Compare Live GPU Results "
        f"({storage.upper()} | {family}/{task} | "
        f"{(summary['hardware'] or {}).get('name', 'GPU')}) ==="
    )
    if storage == "offload" and "standard" in mech_data and "acceptmoe" in mech_data:
        for method in ("standard", "acceptmoe"):
            cell = mech_data[method]
            diff = cell["gates"]["physical_offload"]["differential"]
            toks = float(cell["summary"]["total_output_tokens"])
            wall = float(cell["summary"]["total_request_wall_s"])
            h2d_mib_tok = (float(diff["bytes_h2d"]) / MIB) / toks
            hits = float(diff["hits"])
            misses = float(diff["misses"])
            hit_rate = 100.0 * hits / max(1.0, hits + misses)
            stall_pct = 100.0 * float(diff.get("fetch_stall_s") or 0.0) / wall
            summary[method].update({
                "h2d_mib_per_output_token": h2d_mib_tok,
                "cache_hit_rate_percent": hit_rate,
                "fetch_stall_percent": stall_pct,
            })
        h2d_red = 100.0 * (
            1.0
            - summary["acceptmoe"]["h2d_mib_per_output_token"]
            / summary["standard"]["h2d_mib_per_output_token"]
        )
        hit_gain = (
            summary["acceptmoe"]["cache_hit_rate_percent"]
            - summary["standard"]["cache_hit_rate_percent"]
        )
        summary["h2d_reduction_percent"] = h2d_red
        summary["cache_hit_gain_pp"] = hit_gain
        print(
            f"{'Method':16s} | {'Throughput':>12s} | {'Mean tau':>8s} | "
            f"{'H2D MiB/tok':>12s} | {'Cache Hit':>10s} | {'Fetch Stall':>11s}"
        )
        print("-" * 82)
        for label, key in (("Standard SD", "standard"), ("AcceptMoE", "acceptmoe")):
            row = summary[key]
            tau_s = f"{row['accepted_length']:.2f}" if row["accepted_length"] else "N/A"
            print(
                f"{label:16s} | {row['output_tokens_per_s']:9.2f} t/s | {tau_s:>8s} | "
                f"{row['h2d_mib_per_output_token']:12.1f} | "
                f"{row['cache_hit_rate_percent']:9.1f}% | "
                f"{row['fetch_stall_percent']:10.1f}%"
            )
        print(
            f"Speedup: {speedup:.2f}x | H2D Reduction: -{h2d_red:.1f}% | "
            f"Cache Hit Gain: +{hit_gain:.1f} pp"
        )
    else:
        print(f"{'Method':16s} | {'Throughput':>12s} | {'Mean tau':>8s}")
        print("-" * 44)
        for label, key in (("Standard SD", "standard"), ("AcceptMoE", "acceptmoe")):
            row = summary[key]
            tau_s = f"{row['accepted_length']:.2f}" if row["accepted_length"] else "N/A"
            print(f"{label:16s} | {row['output_tokens_per_s']:9.2f} t/s | {tau_s:>8s}")
        print(f"Speedup: {speedup:.2f}x")

    runtime.write_json(out_dir / "quick_compare_summary.json", summary)

    # Render quick_compare.{pdf,png}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_dir = ROOT / "scripts" / "figures"
        if str(fig_dir) not in sys.path:
            sys.path.insert(0, str(fig_dir))
        from plotstyle import COLORS, use_paper_style  # noqa: E402

        use_paper_style()
        has_offload = "h2d_reduction_percent" in summary
        ncols = 3 if has_offload else 2
        fig, axes = plt.subplots(1, ncols, figsize=(3.2 * ncols, 2.7), dpi=220)
        labels = ["Standard SD", "AcceptMoE"]
        colors = [COLORS["sd"], COLORS["ours"]]

        # Panel 1: Throughput
        ax = axes[0]
        vals = [sd_tps, am_tps]
        bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.7, width=0.52)
        ax.set_ylabel("Output throughput (tok/s)")
        ax.set_title(f"(a) Throughput ({speedup:.2f}×)", fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.28)
        ax.grid(True, axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        if has_offload:
            # Panel 2: H2D MiB/tok
            ax = axes[1]
            vals = [
                summary["standard"]["h2d_mib_per_output_token"],
                summary["acceptmoe"]["h2d_mib_per_output_token"],
            ]
            bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.7, width=0.52)
            ax.set_ylabel("H2D traffic (MiB / token)")
            ax.set_title(f"(b) Expert H2D (-{summary['h2d_reduction_percent']:.1f}%)", fontweight="bold")
            ax.set_ylim(0, max(vals) * 1.28)
            ax.grid(True, axis="y", alpha=0.25)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")

            # Panel 3: Cache Hit Rate
            ax = axes[2]
            vals = [
                summary["standard"]["cache_hit_rate_percent"],
                summary["acceptmoe"]["cache_hit_rate_percent"],
            ]
            bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.7, width=0.52)
            ax.set_ylabel("Expert cache hit rate (%)")
            ax.set_title(f"(c) Cache Hit (+{summary['cache_hit_gain_pp']:.1f} pp)", fontweight="bold")
            ax.set_ylim(0, 108)
            ax.grid(True, axis="y", alpha=0.25)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        else:
            ax = axes[1]
            vals = [float(sd_tau or 0.0), float(am_tau or 0.0)]
            bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.7, width=0.52)
            ax.set_ylabel("Mean accepted length (tokens)")
            ax.set_title("(b) Mean Accepted Length", fontweight="bold")
            ax.set_ylim(0, max(vals + [1.0]) * 1.28)
            ax.grid(True, axis="y", alpha=0.25)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        fig.suptitle(
            f"AcceptMoE Live GPU Quick-Compare ({storage.upper()}, {family}/{task})",
            fontsize=9.5, fontweight="bold", y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out_dir / "quick_compare.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "quick_compare.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved quick-compare chart -> {out_dir / 'quick_compare.png'} (.pdf)")
    except ImportError:
        print("(matplotlib not installed; skipping quick_compare chart)")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models = resolve_models(args)
    out_dir = (
        args.out_dir.resolve()
        if args.out_dir is not None
        else (ROOT / "outputs" / "reproduced" / args.suite).resolve()
    )
    cells_dir = out_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs(args, models, cells_dir)
    print(f"Planned {len(jobs)} job(s) for suite '{args.suite}' -> {cells_dir}")

    if args.dry_run:
        for idx, job in enumerate(jobs, start=1):
            status = "SKIP (passed)" if (not args.overwrite and _is_already_passed(job.output)) else "RUN"
            print(f"  [{idx}/{len(jobs)}] [{status}] {job.label}")
            print("     " + " ".join(job.command))
        return 0

    for idx, job in enumerate(jobs, start=1):
        if not args.overwrite and _is_already_passed(job.output):
            print(f"[{idx}/{len(jobs)}] SKIP (already passed): {job.label}")
            continue
        _remove_stale_artifacts(job.output)
        print(f"[{idx}/{len(jobs)}] RUN: {job.label}", flush=True)
        completed = subprocess.run(job.command, check=False)
        if completed.returncode != 0:
            raise SystemExit(
                f"Job failed ({job.label}) with exit code {completed.returncode}. "
                f"Inspect {job.output} and {job.output.with_suffix(job.output.suffix + '.server.log')}."
            )

    if args.suite == "quick-compare":
        render_quick_compare(jobs, out_dir)

    if args.aggregate_and_plot:
        agg_dir = out_dir / "aggregated"
        fig_dir = out_dir / "figures"
        summary = aggregate_results.aggregate_directory(
            cells_dir=cells_dir,
            out_dir=agg_dir,
            allow_partial=True,
        )
        print("Aggregated reproduced snapshots ->", json.dumps(summary, indent=2))
        from scripts.figures import plot_all_figures  # noqa: E402

        written = plot_all_figures.generate_figures(
            data_dir=agg_dir,
            out_dir=fig_dir,
            figures="all",
        )
        print(f"Plotted {', '.join(written)} -> {fig_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
