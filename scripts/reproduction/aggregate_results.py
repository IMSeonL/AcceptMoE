#!/usr/bin/env python3
"""Aggregate raw reproduction cell JSONs into paper-schema summary snapshots.

Reads ``acceptmoe.speed_cell.v1`` (from ``run_speed.py``) and
``acceptmoe.accuracy_cell.v2`` (from ``run_accuracy.py``) files under
``--cells-dir`` and writes paper-compatible JSON files into ``--out-dir``:

  - ``hbm_throughput.json``
  - ``offload_results.json``
  - ``main_accuracy.json``
  - ``budget_sweep.json``

The emitted directory can be fed directly into:
  - ``scripts/figures/plot_all_figures.py --data-dir <out-dir>``
  - ``scripts/reproduction/check_reported.py --data-dir <out-dir>``
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.reproduction import runtime  # noqa: E402


FAMILIES = ("instruct", "coder", "gptoss")
TASKS = ("gsm8k", "math500", "humaneval", "mbpp")
TASK_DISPLAY = {
    "gsm8k": "GSM8K",
    "math500": "MATH500",
    "humaneval": "HumanEval",
    "mbpp": "MBPP",
}
HBM_MODEL_NAMES = {
    "instruct": "Qwen3-Instruct",
    "coder": "Qwen3-Coder",
    "gptoss": "GPT-OSS-120B",
}
OFFLOAD_MODEL_NAMES = {
    "instruct": "Qwen3 Instruct",
    "coder": "Qwen3 Coder",
    "gptoss": "GPT-OSS 120B",
}
SPEED_METHOD_LABELS = {
    "vanilla": "Vanilla AR",
    "standard": "Standard SD",
    "acceptmoe-no-pruning": "AcceptMoE (no pruning)",
    "acceptmoe": "AcceptMoE",
}
ACCURACY_METHOD_LABELS = {
    "vanilla": "Vanilla AR",
    "standard": "Standard SD",
    "count": "Count-B",
    "moespec": "MoE-Spec-B",
    "acceptmoe-fixed": "AcceptMoE fixed",
    "acceptmoe": "AcceptMoE",
}
TAU_METHOD_LABELS = {
    "standard": "Standard SD",
    "moespec": "MoE-Spec-B",
    "acceptmoe": "AcceptMoE",
}
COLUMN_ORDER = [f"{t}/{f}" for t in TASKS for f in FAMILIES]
TOP_K_BY_FAMILY = {"instruct": 8, "coder": 8, "gptoss": 4}
MIB = float(1024 ** 2)


def extract_accuracy_fraction(task: str, metrics: dict[str, Any]) -> float:
    """Extract the task's primary lm-eval accuracy metric as a [0, 1] fraction."""
    if not isinstance(metrics, dict):
        raise ValueError("accuracy cell metrics must be a JSON object")
    preferred: dict[str, tuple[str, ...]] = {
        "gsm8k": (
            "exact_match,flexible-extract",
            "exact_match,strict-match",
            "exact_match,none",
        ),
        "math500": (
            "math_verify,none",
            "exact_match,none",
        ),
        "humaneval": (
            "pass@1,create_test",
            "pass@1,none",
            "pass_at_1,none",
        ),
        "mbpp": (
            "pass_at_1,none",
            "pass@1,none",
            "pass_at_1,create_test",
            "pass@1,create_test",
        ),
    }
    for key in preferred.get(task, ()):
        if key in metrics and metrics[key] is not None:
            val = float(metrics[key])
            return val / 100.0 if val > 1.0 else val
    # Fallback substring search (excluding *_stderr keys)
    tokens = ("exact_match", "math_verify", "pass@1", "pass_at_1")
    for k, v in metrics.items():
        if "stderr" in k or v is None:
            continue
        if any(tok in k for tok in tokens) and isinstance(v, (int, float)):
            val = float(v)
            return val / 100.0 if val > 1.0 else val
    raise KeyError(f"no primary accuracy metric found for task={task!r} in {sorted(metrics)}")


def _load_cells(
    cells_dir: Path,
    *,
    include_failed: bool = False,
) -> tuple[list[tuple[Path, dict]], list[tuple[Path, dict]], int]:
    speed_cells: list[tuple[Path, dict]] = []
    acc_cells: list[tuple[Path, dict]] = []
    skipped_failed = 0
    for path in sorted(Path(cells_dir).rglob("*.json")):
        if path.name.endswith(".physical.json") or ".lmeval" in path.parts:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        schema = payload.get("schema")
        if schema not in ("acceptmoe.speed_cell.v1", "acceptmoe.accuracy_cell.v2"):
            continue
        if payload.get("status") != "passed" and not include_failed:
            skipped_failed += 1
            continue
        if schema == "acceptmoe.speed_cell.v1":
            speed_cells.append((path, payload))
        else:
            acc_cells.append((path, payload))
    return speed_cells, acc_cells, skipped_failed


def _differential_counters(path: Path, cell: dict) -> dict[str, Any] | None:
    phys = (cell.get("gates") or {}).get("physical_offload") or {}
    diff = phys.get("differential")
    if isinstance(diff, dict) and diff:
        return diff
    sibling = path.with_suffix(path.suffix + ".physical.json")
    if sibling.is_file():
        try:
            raw = json.loads(sibling.read_text(encoding="utf-8"))
            agg = raw.get("aggregate")
            if isinstance(agg, dict) and agg:
                return agg
        except Exception:
            pass
    return None


def _aggregate_hbm_throughput(
    speed_cells: list[tuple[Path, dict]],
    *,
    allow_partial: bool,
) -> tuple[dict | None, dict[str, list[float | None]]]:
    """Build hbm_throughput.json payload and HBM accepted_length (tau) series."""
    hbm_cells = [
        (p, c) for p, c in speed_cells
        if (c.get("protocol") or {}).get("storage") == "hbm"
        and (c.get("protocol") or {}).get("mode") != "smoke"
    ]
    if not hbm_cells:
        return None, {}

    # Deduplicate by (task, family, method, repetition), keeping latest path
    dedup: dict[tuple[str, str, str, int], dict] = {}
    for _p, cell in hbm_cells:
        proto = cell["protocol"]
        key = (
            str(proto["task"]),
            str(proto["family"]),
            str(proto["method"]),
            int(proto.get("repetition") or 1),
        )
        dedup[key] = cell

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for (task, family, method, _rep), cell in sorted(dedup.items()):
        grouped[(task, family, method)].append(cell)

    throughput_by_task: dict[str, dict[str, list[float | None]]] = {}
    methods_for_hbm = ("vanilla", "standard", "acceptmoe")
    missing_pairs = 0
    for task in TASKS:
        task_label = TASK_DISPLAY[task]
        task_block: dict[str, list[float | None]] = {}
        for method in methods_for_hbm:
            label = SPEED_METHOD_LABELS[method]
            vals: list[float | None] = []
            for family in FAMILIES:
                reps = grouped.get((task, family, method), [])
                if not reps:
                    vals.append(None)
                    missing_pairs += 1
                    continue
                tot_tok = sum(float(c["summary"]["total_output_tokens"]) for c in reps)
                tot_wall = sum(float(c["summary"]["total_request_wall_s"]) for c in reps)
                vals.append(tot_tok / tot_wall if tot_wall > 0 else None)
            task_block[label] = vals
        if not allow_partial or any(
            v is not None for arr in task_block.values() for v in arr
        ):
            throughput_by_task[task_label] = task_block

    if not allow_partial and missing_pairs > 0:
        raise RuntimeError(
            f"Incomplete HBM throughput grid ({missing_pairs} missing cells). "
            "Pass --allow-partial to aggregate partial runs."
        )

    # Pooled accepted length (tau) across HBM speed reps
    tau_table: dict[str, list[float | None]] = {}
    for method, label in TAU_METHOD_LABELS.items():
        row: list[float | None] = []
        any_present = False
        for task in TASKS:
            for family in FAMILIES:
                reps = grouped.get((task, family, method), [])
                if not reps:
                    row.append(None)
                    continue
                tot_tok = 0.0
                tot_verify = 0.0
                for c in reps:
                    rows = c.get("rows") or []
                    if rows:
                        tot_tok += sum(float(r.get("completion_tokens") or 0) for r in rows)
                        tot_verify += sum(float(r.get("spec_verify_ct") or 0) for r in rows)
                if tot_verify > 0:
                    row.append(round(tot_tok / tot_verify, 2))
                    any_present = True
                else:
                    taus = [
                        float(c["summary"]["accepted_length"])
                        for c in reps
                        if c.get("summary", {}).get("accepted_length") is not None
                    ]
                    if taus:
                        row.append(round(statistics.mean(taus), 2))
                        any_present = True
                    else:
                        row.append(None)
        if any_present:
            tau_table[label] = row

    sample_hw = sorted({
        str((c.get("hardware") or {}).get("name") or "unknown")
        for _p, c in hbm_cells
    })
    payload = {
        "schema": "acceptmoe.reported_hbm_throughput.v1",
        "protocol": {
            "hardware": ", ".join(sample_hw),
            "batch_size": 1,
            "aggregation": "pooled",
        },
        "reproduced_cells_count": {
            "hbm_speed_cells": len(dedup),
            "partial": missing_pairs > 0,
        },
        "model_order": [HBM_MODEL_NAMES[f] for f in FAMILIES],
        "throughput_by_task": throughput_by_task,
    }
    return payload, tau_table


def _aggregate_offload(
    speed_cells: list[tuple[Path, dict]],
    *,
    allow_partial: bool,
) -> dict | None:
    """Build offload_results.json from formal timing and full-counter mechanism cells."""
    offload_cells = [
        (p, c) for p, c in speed_cells
        if (c.get("protocol") or {}).get("storage") == "offload"
        and (c.get("protocol") or {}).get("mode") != "smoke"
    ]
    if not offload_cells:
        return None

    formal_dedup: dict[tuple[str, str, str, int], dict] = {}
    mech_dedup: dict[tuple[str, str, str], tuple[Path, dict]] = {}
    for p, cell in offload_cells:
        proto = cell["protocol"]
        mode = str(proto.get("mode") or "")
        stats_mode = str(proto.get("stats_mode") or "")
        task = str(proto["task"])
        family = str(proto["family"])
        method = str(proto["method"])
        if mode == "mechanism" or stats_mode == "full":
            mech_dedup[(task, family, method)] = (p, cell)
        elif mode == "formal" or stats_mode == "minimum":
            rep = int(proto.get("repetition") or 1)
            formal_dedup[(task, family, method, rep)] = cell

    offload_methods = ("vanilla", "standard", "acceptmoe-no-pruning", "acceptmoe")
    out: dict[str, Any] = {
        "model_order": [OFFLOAD_MODEL_NAMES[f] for f in FAMILIES],
        "reproduced_cells_count": {
            "offload_formal_cells": len(formal_dedup),
            "offload_mechanism_cells": len(mech_dedup),
        },
    }

    missing_formal = 0
    if formal_dedup:
        by_tfm: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        by_fmr: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
        for (task, family, method, rep), cell in sorted(formal_dedup.items()):
            by_tfm[(task, family, method)].append(cell)
            by_fmr[(family, method, rep)].append(cell)

        throughput_by_task: dict[str, dict[str, list[float | None]]] = {}
        for task in TASKS:
            task_label = TASK_DISPLAY[task]
            task_block: dict[str, list[float | None]] = {}
            for method in offload_methods:
                label = SPEED_METHOD_LABELS[method]
                vals: list[float | None] = []
                for family in FAMILIES:
                    reps = by_tfm.get((task, family, method), [])
                    if not reps:
                        vals.append(None)
                        missing_formal += 1
                        continue
                    tps = [float(c["summary"]["output_tokens_per_s"]) for c in reps]
                    vals.append(round(statistics.median(tps), 4))
                task_block[label] = vals
            if not allow_partial or any(
                v is not None for arr in task_block.values() for v in arr
            ):
                throughput_by_task[task_label] = task_block
        out["throughput_by_task"] = throughput_by_task

        model_pooled_tp: dict[str, dict[str, float]] = {}
        for family in FAMILIES:
            m_name = OFFLOAD_MODEL_NAMES[family]
            m_block: dict[str, float] = {}
            for method in offload_methods:
                label = SPEED_METHOD_LABELS[method]
                rep_ids = sorted({
                    rep for (f, m, rep) in by_fmr if f == family and m == method
                })
                rep_pooled: list[float] = []
                for rep in rep_ids:
                    cells = by_fmr[(family, method, rep)]
                    if not allow_partial and len(cells) < len(TASKS):
                        continue
                    tot_tok = sum(float(c["summary"]["total_output_tokens"]) for c in cells)
                    tot_wall = sum(float(c["summary"]["total_request_wall_s"]) for c in cells)
                    if tot_wall > 0:
                        rep_pooled.append(tot_tok / tot_wall)
                if rep_pooled:
                    m_block[label] = round(statistics.median(rep_pooled), 2)
            if m_block:
                model_pooled_tp[m_name] = m_block
        if model_pooled_tp:
            out["model_pooled_throughput"] = model_pooled_tp

    missing_mech = 0
    if mech_dedup:
        stall_by_task: dict[str, dict[str, list[float | None]]] = {}
        stall_accum: dict[tuple[str, str], list[float]] = defaultdict(list)
        transfer_accum: dict[tuple[str, str], dict[str, float]] = defaultdict(
            lambda: {"bytes_h2d": 0.0, "tokens": 0.0, "hits": 0.0, "misses": 0.0}
        )
        for task in TASKS:
            task_label = TASK_DISPLAY[task]
            task_block: dict[str, list[float | None]] = {}
            for method in offload_methods:
                label = SPEED_METHOD_LABELS[method]
                vals: list[float | None] = []
                for family in FAMILIES:
                    pair = mech_dedup.get((task, family, method))
                    if not pair:
                        vals.append(None)
                        missing_mech += 1
                        continue
                    path, cell = pair
                    diff = _differential_counters(path, cell)
                    wall_s = float(cell["summary"]["total_request_wall_s"])
                    tokens = float(cell["summary"]["total_output_tokens"])
                    if diff is None or wall_s <= 0 or tokens <= 0:
                        vals.append(None)
                        missing_mech += 1
                        continue
                    stall_pct = 100.0 * float(diff.get("fetch_stall_s") or 0.0) / wall_s
                    vals.append(round(stall_pct, 1))
                    stall_accum[(family, method)].append(stall_pct)
                    acc = transfer_accum[(family, method)]
                    acc["bytes_h2d"] += float(diff.get("bytes_h2d") or 0.0)
                    acc["tokens"] += tokens
                    acc["hits"] += float(diff.get("hits") or 0.0)
                    acc["misses"] += float(diff.get("misses") or 0.0)
                task_block[label] = vals
            if not allow_partial or any(
                v is not None for arr in task_block.values() for v in arr
            ):
                stall_by_task[task_label] = task_block

        by_model_mean: dict[str, list[float | None]] = {}
        for method in offload_methods:
            label = SPEED_METHOD_LABELS[method]
            means: list[float | None] = []
            for family in FAMILIES:
                items = stall_accum.get((family, method), [])
                means.append(round(statistics.mean(items), 1) if items else None)
            by_model_mean[label] = means

        out["stall_share_of_wall_percent"] = {
            "note": (
                "Fetch-stall time as a percentage of wall time, aggregated from "
                "instrumented stats_mode=full mechanism runs (excluded from timing)."
            ),
            "by_task": stall_by_task,
            "by_model_mean": by_model_mean,
        }

        model_pooled_transfer: dict[str, dict[str, dict[str, float]]] = {}
        for family in FAMILIES:
            m_name = OFFLOAD_MODEL_NAMES[family]
            m_block: dict[str, dict[str, float]] = {}
            for method in offload_methods:
                acc = transfer_accum.get((family, method))
                if not acc or acc["tokens"] <= 0:
                    continue
                total_lookups = acc["hits"] + acc["misses"]
                m_block[SPEED_METHOD_LABELS[method]] = {
                    "h2d_mib_per_output_token": round((acc["bytes_h2d"] / MIB) / acc["tokens"], 2),
                    "cache_hit_rate": round(
                        acc["hits"] / total_lookups if total_lookups > 0 else 0.0,
                        4,
                    ),
                }
            if m_block:
                model_pooled_transfer[m_name] = m_block
        if model_pooled_transfer:
            out["model_pooled_transfer"] = model_pooled_transfer

    out["reproduced_cells_count"]["partial"] = (
        (bool(formal_dedup) and missing_formal > 0)
        or (bool(mech_dedup) and missing_mech > 0)
    )
    if not allow_partial:
        if formal_dedup and missing_formal > 0:
            raise RuntimeError(
                f"Incomplete offload formal grid ({missing_formal} missing cells). "
                "Pass --allow-partial to aggregate partial runs."
            )
        if mech_dedup and missing_mech > 0:
            raise RuntimeError(
                f"Incomplete offload mechanism grid ({missing_mech} missing cells). "
                "Pass --allow-partial to aggregate partial runs."
            )
    return out


def _aggregate_accuracy_and_sweep(
    acc_cells: list[tuple[Path, dict]],
    tau_table: dict[str, list[float | None]],
    *,
    allow_partial: bool,
) -> tuple[dict | None, dict | None]:
    formal_acc = [
        (p, c) for p, c in acc_cells
        if (c.get("protocol") or {}).get("mode") != "smoke"
    ]
    if not formal_acc:
        return None, None

    main_rows: dict[str, dict[str, float]] = defaultdict(dict)
    sweep_points: dict[str, dict[str, float]] = defaultdict(dict)
    adaptive_fractions: dict[str, float] = {}
    sweep_b0: dict[str, int] = {}

    for _p, cell in formal_acc:
        proto = cell["protocol"]
        storage = str(proto["storage"])
        family = str(proto["family"])
        task = str(proto["task"])
        method = str(proto["method"])
        col = f"{task}/{family}"
        frac = extract_accuracy_fraction(task, cell.get("metrics") or {})
        pct = round(frac * 100.0, 2)
        pair_label = f"{HBM_MODEL_NAMES[family]} / {TASK_DISPLAY[task]}"

        if storage == "hbm":
            if method == "acceptmoe-fixed" and proto.get("budget") is not None:
                budget = int(proto["budget"])
                sweep_points[pair_label][str(budget)] = round(frac, 4)
                sweep_b0[pair_label] = int(
                    proto.get("paper_b0") or runtime.paper_budget(family, task)
                )
                if proto.get("matches_paper_b0") is True or budget == sweep_b0[pair_label]:
                    main_rows["AcceptMoE fixed"][col] = pct
            elif method in ACCURACY_METHOD_LABELS:
                main_rows[ACCURACY_METHOD_LABELS[method]][col] = pct
                if method == "acceptmoe":
                    adaptive_fractions[pair_label] = round(frac, 4)
        elif storage == "offload":
            if method == "acceptmoe":
                main_rows["AcceptMoE offload"][col] = pct
            elif method == "acceptmoe-no-pruning":
                main_rows["AcceptMoE offload (no pruning)"][col] = pct
            elif method == "standard":
                main_rows["Standard SD offload"][col] = pct

    main_payload: dict | None = None
    if main_rows:
        ordered_methods = [
            "Vanilla AR",
            "Standard SD",
            "Count-B",
            "MoE-Spec-B",
            "AcceptMoE fixed",
            "AcceptMoE",
            "AcceptMoE offload",
            "AcceptMoE offload (no pruning)",
            "Standard SD offload",
        ]
        accuracy_dict: dict[str, list[float | None]] = {}
        missing_main = 0
        core_methods = {
            "Vanilla AR", "Standard SD", "Count-B", "MoE-Spec-B",
            "AcceptMoE fixed", "AcceptMoE", "AcceptMoE offload",
        }
        for label in ordered_methods:
            if label not in main_rows:
                continue
            row = [main_rows[label].get(col) for col in COLUMN_ORDER]
            if label in core_methods:
                missing_main += sum(1 for v in row if v is None)
            accuracy_dict[label] = row

        if not allow_partial and (
            missing_main > 0 or not core_methods.issubset(accuracy_dict)
        ):
            raise RuntimeError(
                "Incomplete main accuracy grid. Pass --allow-partial to aggregate partial runs."
            )
        b0_list = [
            runtime.paper_budget(col.split("/")[1], col.split("/")[0])
            for col in COLUMN_ORDER
        ]
        main_payload = {
            "schema": "acceptmoe.reported_main_accuracy.v1",
            "units": "percent",
            "reproduced_cells_count": {
                "accuracy_cells": len(formal_acc),
                "partial": missing_main > 0 or not core_methods.issubset(accuracy_dict),
            },
            "column_order": COLUMN_ORDER,
            "expert_budget_b0": b0_list,
            "accepted_length": tau_table,
            "accuracy": accuracy_dict,
        }

    sweep_payload: dict | None = None
    if sweep_points:
        sweeps_dict: dict[str, dict[str, Any]] = {}
        for pair_label, pts in sorted(sweep_points.items()):
            ordered_pts = {str(b): pts[str(b)] for b in sorted(int(k) for k in pts)}
            entry: dict[str, Any] = {
                "B0": sweep_b0[pair_label],
                "points": ordered_pts,
            }
            if pair_label in adaptive_fractions:
                entry["adaptive"] = adaptive_fractions[pair_label]
            sweeps_dict[pair_label] = entry
        sweep_payload = {
            "top_k": TOP_K_BY_FAMILY,
            "reproduced_cells_count": {
                "sweep_pairs": len(sweeps_dict),
                "sweep_points": sum(len(v["points"]) for v in sweeps_dict.values()),
            },
            "sweeps": sweeps_dict,
        }
    return main_payload, sweep_payload


def aggregate_directory(
    *,
    cells_dir: Path,
    out_dir: Path,
    allow_partial: bool = False,
    include_failed: bool = False,
) -> dict[str, Any]:
    speed_cells, acc_cells, skipped_failed = _load_cells(
        cells_dir, include_failed=include_failed
    )
    if not speed_cells and not acc_cells:
        raise RuntimeError(f"No passed AcceptMoE cell JSONs found under {cells_dir}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    hbm_payload, tau_table = _aggregate_hbm_throughput(
        speed_cells, allow_partial=allow_partial
    )
    if hbm_payload is not None:
        runtime.write_json(out_dir / "hbm_throughput.json", hbm_payload)
        written.append("hbm_throughput.json")

    offload_payload = _aggregate_offload(speed_cells, allow_partial=allow_partial)
    if offload_payload is not None:
        runtime.write_json(out_dir / "offload_results.json", offload_payload)
        written.append("offload_results.json")

    main_payload, sweep_payload = _aggregate_accuracy_and_sweep(
        acc_cells, tau_table, allow_partial=allow_partial
    )
    if main_payload is not None:
        runtime.write_json(out_dir / "main_accuracy.json", main_payload)
        written.append("main_accuracy.json")
    if sweep_payload is not None:
        runtime.write_json(out_dir / "budget_sweep.json", sweep_payload)
        written.append("budget_sweep.json")

    return {
        "cells_dir": str(Path(cells_dir).resolve()),
        "out_dir": str(out_dir.resolve()),
        "speed_cells_loaded": len(speed_cells),
        "accuracy_cells_loaded": len(acc_cells),
        "skipped_failed_cells": skipped_failed,
        "written_files": written,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate raw run_speed.py / run_accuracy.py cell JSONs into paper-schema snapshots."
    )
    parser.add_argument(
        "--cells-dir", type=Path, required=True,
        help="Directory containing raw acceptmoe.speed_cell.v1 / accuracy_cell.v2 JSON files.",
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True,
        help="Output directory for aggregated paper-schema JSON files.",
    )
    parser.add_argument(
        "--allow-partial", action="store_true",
        help="Allow aggregating subsets of models, tasks, methods, or repetitions.",
    )
    parser.add_argument(
        "--include-failed", action="store_true",
        help="Include cells whose status != 'passed' (not recommended for formal reporting).",
    )
    args = parser.parse_args()
    summary = aggregate_directory(
        cells_dir=args.cells_dir,
        out_dir=args.out_dir,
        allow_partial=args.allow_partial,
        include_failed=args.include_failed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
