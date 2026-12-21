#!/usr/bin/env python3
"""Recompute paper headline values from archived or reproduced result snapshots."""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "data" / "reported"


def load(name: str, data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    with (Path(data_dir) / name).open(encoding="utf-8") as handle:
        return json.load(handle)


def round_half_up(value: float, digits: int = 2) -> float:
    quant = Decimal("1") if digits == 0 else Decimal(f"1e-{digits}")
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


def ratios(data: dict, numerator: str, denominator: str) -> list[float]:
    values = []
    for task in data.get("throughput_by_task", {}).values():
        num_list = task.get(numerator) or []
        den_list = task.get(denominator) or []
        for high, low in zip(num_list, den_list):
            if high is None or low is None or float(low) <= 0.0:
                continue
            values.append(float(high) / float(low))
    return values


def close(observed: float, expected: float, tolerance: float = 1e-9) -> None:
    if abs(observed - expected) > tolerance:
        raise AssertionError(f"{observed} != {expected} within {tolerance}")


def compute(
    data_dir: str | Path | None = None,
    *,
    assert_paper: bool | None = None,
) -> dict:
    resolved_dir = Path(data_dir).resolve() if data_dir is not None else DEFAULT_DATA_DIR.resolve()
    if assert_paper is None:
        assert_paper = resolved_dir == DEFAULT_DATA_DIR.resolve()

    result: dict = {"data_dir": str(resolved_dir)}

    hbm_path = resolved_dir / "hbm_throughput.json"
    offload_path = resolved_dir / "offload_results.json"
    accuracy_path = resolved_dir / "main_accuracy.json"
    ablations_path = resolved_dir / "accuracy_ablations.json"
    sweep_path = resolved_dir / "budget_sweep.json"

    hbm_speedups: list[float] = []
    if hbm_path.is_file():
        hbm = load("hbm_throughput.json", resolved_dir)
        hbm_speedups = ratios(hbm, "AcceptMoE", "Standard SD")
        if hbm_speedups:
            result["hbm"] = {
                "n_pairs": len(hbm_speedups),
                "mean_pair_speedup": statistics.mean(hbm_speedups),
                "min_pair_speedup": min(hbm_speedups),
                "max_pair_speedup": max(hbm_speedups),
            }

    h2d_reduction: list[float] = []
    hit_gain_pp: list[float] = []
    pruning_h2d_reduction: list[float] = []
    pruning_hit_gain_pp: list[float] = []
    pruning_tp_gain: list[float] = []
    if offload_path.is_file():
        offload = load("offload_results.json", resolved_dir)
        offload_speedups = ratios(offload, "AcceptMoE", "Standard SD")
        offload_summary: dict = {}
        if offload_speedups:
            offload_summary.update({
                "n_pairs": len(offload_speedups),
                "mean_pair_speedup": statistics.mean(offload_speedups),
                "min_pair_speedup": min(offload_speedups),
                "max_pair_speedup": max(offload_speedups),
            })
        models = offload.get("model_order") or []
        transfer = offload.get("model_pooled_transfer") or {}
        h2d_map: dict[str, float] = {}
        hit_map: dict[str, float] = {}
        prune_h2d_map: dict[str, float] = {}
        prune_hit_map: dict[str, float] = {}
        for model in models:
            mt = transfer.get(model) or {}
            if "AcceptMoE" in mt and "Standard SD" in mt:
                sd_h2d = mt["Standard SD"].get("h2d_mib_per_output_token")
                am_h2d = mt["AcceptMoE"].get("h2d_mib_per_output_token")
                if sd_h2d and am_h2d is not None:
                    val = 100.0 * (1.0 - am_h2d / sd_h2d)
                    h2d_map[model] = val
                    h2d_reduction.append(val)
                sd_hit = mt["Standard SD"].get("cache_hit_rate")
                am_hit = mt["AcceptMoE"].get("cache_hit_rate")
                if sd_hit is not None and am_hit is not None:
                    val = 100.0 * (am_hit - sd_hit)
                    hit_map[model] = val
                    hit_gain_pp.append(val)
            if "AcceptMoE" in mt and "AcceptMoE (no pruning)" in mt:
                np_h2d = mt["AcceptMoE (no pruning)"].get("h2d_mib_per_output_token")
                am_h2d = mt["AcceptMoE"].get("h2d_mib_per_output_token")
                if np_h2d and am_h2d is not None:
                    val = 100.0 * (1.0 - am_h2d / np_h2d)
                    prune_h2d_map[model] = val
                    pruning_h2d_reduction.append(val)
                np_hit = mt["AcceptMoE (no pruning)"].get("cache_hit_rate")
                am_hit = mt["AcceptMoE"].get("cache_hit_rate")
                if np_hit is not None and am_hit is not None:
                    val = 100.0 * (am_hit - np_hit)
                    prune_hit_map[model] = val
                    pruning_hit_gain_pp.append(val)
        if h2d_map:
            offload_summary["h2d_reduction_percent"] = h2d_map
        if hit_map:
            offload_summary["cache_hit_gain_pp"] = hit_map
        if prune_h2d_map:
            offload_summary["pruning_h2d_reduction_percent"] = prune_h2d_map
        if prune_hit_map:
            offload_summary["pruning_cache_hit_gain_pp"] = prune_hit_map

        pooled_tp = offload.get("model_pooled_throughput") or {}
        prune_tp_map: dict[str, float] = {}
        for model in models:
            mp = pooled_tp.get(model) or {}
            am_tp = mp.get("AcceptMoE")
            np_tp = mp.get("AcceptMoE (no pruning)")
            if am_tp is not None and np_tp:
                val = 100.0 * (am_tp / np_tp - 1.0)
                prune_tp_map[model] = val
                pruning_tp_gain.append(val)
        if prune_tp_map:
            offload_summary["pruning_pooled_throughput_gain_percent"] = prune_tp_map
        if offload_summary:
            result["offload"] = offload_summary

    accuracy_mean: dict[str, float] = {}
    comparisons: dict[str, float] = {}
    if accuracy_path.is_file():
        accuracy = load("main_accuracy.json", resolved_dir)
        for method, values in (accuracy.get("accuracy") or {}).items():
            present = [float(v) for v in values if v is not None]
            if present:
                accuracy_mean[method] = statistics.mean(present)
        if accuracy_mean:
            result["accuracy_mean_percent"] = accuracy_mean
        if "AcceptMoE" in accuracy_mean and "Standard SD" in accuracy_mean:
            comparisons["acceptmoe_vs_standard_sd"] = (
                accuracy_mean["AcceptMoE"] - accuracy_mean["Standard SD"]
            )
        if "AcceptMoE fixed" in accuracy_mean and "MoE-Spec-B" in accuracy_mean:
            comparisons["acceptmoe_fixed_vs_moespec"] = (
                accuracy_mean["AcceptMoE fixed"] - accuracy_mean["MoE-Spec-B"]
            )

    if ablations_path.is_file():
        ablations = load("accuracy_ablations.json", resolved_dir)
        res_pairs = (ablations.get("residency_ranking") or {}).get("pairs") or {}
        nosub_vals = [v["nosub"] * 100.0 for v in res_pairs.values() if v.get("nosub") is not None]
        demand_deltas = [
            (v["demand"] - v["nosub"]) * 100.0
            for v in res_pairs.values()
            if v.get("demand") is not None and v.get("nosub") is not None
        ]
        if nosub_vals:
            comparisons["pruning_nosub_mean_percent"] = statistics.mean(nosub_vals)
        if demand_deltas:
            comparisons["pruning_mean_delta_pp"] = statistics.mean(demand_deltas)
            comparisons["pruning_min_delta_pp"] = min(demand_deltas)
            comparisons["pruning_max_delta_pp"] = max(demand_deltas)

    if sweep_path.is_file():
        sweep = load("budget_sweep.json", resolved_dir)
        sweep_gaps = []
        for pair_data in (sweep.get("sweeps") or {}).values():
            pts = [float(v) for v in (pair_data.get("points") or {}).values() if v is not None]
            adaptive = pair_data.get("adaptive")
            if pts and adaptive is not None:
                sweep_gaps.append(max(pts) * 100.0 - float(adaptive) * 100.0)
        if sweep_gaps:
            comparisons["sweep_mean_gap_to_best_pp"] = statistics.mean(sweep_gaps)
            comparisons["sweep_max_gap_to_best_pp"] = max(sweep_gaps)

    if comparisons:
        result["comparisons_pp"] = comparisons

    if assert_paper:
        close(round(result["hbm"]["mean_pair_speedup"], 3), 1.290)
        close(round(result["hbm"]["min_pair_speedup"], 3), 1.217)
        close(round(result["hbm"]["max_pair_speedup"], 3), 1.339)
        close(round(result["offload"]["mean_pair_speedup"], 2), 2.06)
        close(round(result["offload"]["min_pair_speedup"], 2), 1.54)
        close(round(result["offload"]["max_pair_speedup"], 2), 2.99)
        for observed, expected in zip(h2d_reduction, (73.6, 77.1, 76.0)):
            close(round(observed, 1), expected)
        for observed, expected in zip(hit_gain_pp, (10.8, 12.6, 14.2)):
            close(round(observed, 1), expected)
        for observed, expected in zip(pruning_h2d_reduction, (38.6, 44.3, 48.6)):
            close(round(observed, 1), expected)
        for observed, expected in zip(pruning_hit_gain_pp, (6.9, 7.2, 8.2)):
            close(round(observed, 1), expected)
        for observed, expected in zip(pruning_tp_gain, (4.7, 4.6, 15.1)):
            close(round(observed, 1), expected)
        for method, expected in {
            "Vanilla AR": 91.01,
            "Standard SD": 90.90,
            "Count-B": 82.72,
            "MoE-Spec-B": 88.15,
            "AcceptMoE fixed": 90.60,
            "AcceptMoE": 90.63,
            "AcceptMoE offload": 90.26,
        }.items():
            close(round_half_up(accuracy_mean[method], 2), expected)
        close(round(result["comparisons_pp"]["acceptmoe_vs_standard_sd"], 2), -0.27)
        close(round(result["comparisons_pp"]["acceptmoe_fixed_vs_moespec"], 2), 2.45)
        close(round(result["comparisons_pp"]["pruning_nosub_mean_percent"], 2), 90.53)
        close(round(result["comparisons_pp"]["pruning_mean_delta_pp"], 2), -0.27)
        close(round(result["comparisons_pp"]["sweep_mean_gap_to_best_pp"], 2), 0.97)
        close(round(result["comparisons_pp"]["sweep_max_gap_to_best_pp"], 2), 1.83)
        result["all_paper_headlines_match"] = True
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recompute headline summary metrics from reported or reproduced JSON snapshots."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing aggregated JSON snapshots (default: data/reported).",
    )
    parser.add_argument(
        "--no-assert-paper",
        action="store_true",
        help="Skip strict equality assertions against the archived paper headlines.",
    )
    parser.add_argument("--output")
    args = parser.parse_args()
    assert_paper = (
        False
        if args.no_assert_paper
        else args.data_dir.resolve() == DEFAULT_DATA_DIR.resolve()
    )
    value = compute(args.data_dir, assert_paper=assert_paper)
    text = json.dumps(value, indent=2, sort_keys=True)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
