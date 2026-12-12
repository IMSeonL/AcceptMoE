#!/usr/bin/env python3
"""Recompute the paper's headline values from bundled reported snapshots."""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[2]


def load(name: str) -> dict:
    with (ROOT / "data" / "reported" / name).open(encoding="utf-8") as handle:
        return json.load(handle)


def round_half_up(value: float, digits: int = 2) -> float:
    quant = Decimal("1") if digits == 0 else Decimal(f"1e-{digits}")
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


def ratios(data: dict, numerator: str, denominator: str) -> list[float]:
    values = []
    for task in data["throughput_by_task"].values():
        for high, low in zip(task[numerator], task[denominator]):
            values.append(float(high) / float(low))
    return values


def close(observed: float, expected: float, tolerance: float = 1e-9) -> None:
    if abs(observed - expected) > tolerance:
        raise AssertionError(f"{observed} != {expected} within {tolerance}")


def compute() -> dict:
    hbm = load("hbm_throughput.json")
    offload = load("offload_results.json")
    accuracy = load("main_accuracy.json")
    ablations = load("accuracy_ablations.json")
    sweep = load("budget_sweep.json")

    hbm_speedups = ratios(hbm, "AcceptMoE", "Standard SD")
    offload_speedups = ratios(offload, "AcceptMoE", "Standard SD")
    models = offload["model_order"]
    transfer = offload["model_pooled_transfer"]
    h2d_reduction = [
        100.0 * (
            1.0
            - transfer[model]["AcceptMoE"]["h2d_mib_per_output_token"]
            / transfer[model]["Standard SD"]["h2d_mib_per_output_token"]
        )
        for model in models
    ]
    hit_gain_pp = [
        100.0 * (
            transfer[model]["AcceptMoE"]["cache_hit_rate"]
            - transfer[model]["Standard SD"]["cache_hit_rate"]
        )
        for model in models
    ]
    pruning_h2d_reduction = [
        100.0 * (
            1.0
            - transfer[model]["AcceptMoE"]["h2d_mib_per_output_token"]
            / transfer[model]["AcceptMoE (no pruning)"]["h2d_mib_per_output_token"]
        )
        for model in models
    ]
    pruning_hit_gain_pp = [
        100.0 * (
            transfer[model]["AcceptMoE"]["cache_hit_rate"]
            - transfer[model]["AcceptMoE (no pruning)"]["cache_hit_rate"]
        )
        for model in models
    ]
    pooled_tp = offload["model_pooled_throughput"]
    pruning_tp_gain = [
        100.0 * (
            pooled_tp[model]["AcceptMoE"]
            / pooled_tp[model]["AcceptMoE (no pruning)"]
            - 1.0
        )
        for model in models
    ]

    accuracy_mean = {
        method: statistics.mean(values)
        for method, values in accuracy["accuracy"].items()
    }
    res_pairs = ablations["residency_ranking"]["pairs"]
    nosub_mean = statistics.mean(v["nosub"] * 100.0 for v in res_pairs.values())
    demand_deltas = [(v["demand"] - v["nosub"]) * 100.0 for v in res_pairs.values()]

    sweep_gaps = []
    for pair_data in sweep["sweeps"].values():
        best_fixed = max(float(v) for v in pair_data["points"].values()) * 100.0
        self_sized = float(pair_data["adaptive"]) * 100.0
        sweep_gaps.append(best_fixed - self_sized)

    result = {
        "hbm": {
            "mean_pair_speedup": statistics.mean(hbm_speedups),
            "min_pair_speedup": min(hbm_speedups),
            "max_pair_speedup": max(hbm_speedups),
        },
        "offload": {
            "mean_pair_speedup": statistics.mean(offload_speedups),
            "min_pair_speedup": min(offload_speedups),
            "max_pair_speedup": max(offload_speedups),
            "h2d_reduction_percent": dict(zip(models, h2d_reduction)),
            "cache_hit_gain_pp": dict(zip(models, hit_gain_pp)),
            "pruning_h2d_reduction_percent": dict(zip(models, pruning_h2d_reduction)),
            "pruning_cache_hit_gain_pp": dict(zip(models, pruning_hit_gain_pp)),
            "pruning_pooled_throughput_gain_percent": dict(zip(models, pruning_tp_gain)),
        },
        "accuracy_mean_percent": accuracy_mean,
        "comparisons_pp": {
            "acceptmoe_vs_standard_sd": accuracy_mean["AcceptMoE"] - accuracy_mean["Standard SD"],
            "acceptmoe_fixed_vs_moespec": accuracy_mean["AcceptMoE fixed"] - accuracy_mean["MoE-Spec-B"],
            "pruning_nosub_mean_percent": nosub_mean,
            "pruning_mean_delta_pp": statistics.mean(demand_deltas),
            "pruning_min_delta_pp": min(demand_deltas),
            "pruning_max_delta_pp": max(demand_deltas),
            "sweep_mean_gap_to_best_pp": statistics.mean(sweep_gaps),
            "sweep_max_gap_to_best_pp": max(sweep_gaps),
        },
    }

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    args = parser.parse_args()
    value = compute()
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
