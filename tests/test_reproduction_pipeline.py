"""Unit & contract tests for the Path A/B reproduction, aggregation, plotting, and kernel stack."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from moe_budget import physical_residency
from scripts.figures import plot_all_figures
from scripts.reproduction import (
    aggregate_results,
    check_reported,
    run_experiments,
    run_speed,
    runtime,
)


ROOT = Path(__file__).resolve().parents[1]


def _make_speed_cell(
    *,
    storage: str,
    mode: str,
    family: str,
    method: str,
    task: str,
    rep: int,
    tokens: int,
    wall_s: float,
    verify_ct: int | None = None,
    diff: dict | None = None,
    status: str = "passed",
) -> dict:
    stats_mode = (
        None
        if storage == "hbm"
        else ("full" if mode == "mechanism" else "minimum")
    )
    rows = []
    if verify_ct is not None:
        rows.append({
            "ordinal": 0,
            "completion_tokens": tokens,
            "spec_verify_ct": verify_ct,
            "wall_s": wall_s,
        })
    cell = {
        "schema": "acceptmoe.speed_cell.v1",
        "status": status,
        "protocol": {
            "storage": storage,
            "mode": mode,
            "family": family,
            "method": method,
            "task": task,
            "repetition": rep,
            "stats_mode": stats_mode,
        },
        "hardware": {"available": True, "name": "Test GPU"},
        "rows": rows,
        "summary": {
            "total_output_tokens": tokens,
            "total_request_wall_s": wall_s,
            "output_tokens_per_s": tokens / wall_s,
            "accepted_length": (tokens / verify_ct) if verify_ct else None,
        },
        "gates": {},
    }
    if diff is not None:
        cell["gates"]["physical_offload"] = {
            "pass": True,
            "differential": diff,
        }
    return cell


def _make_accuracy_cell(
    *,
    storage: str,
    family: str,
    method: str,
    task: str,
    metrics: dict,
    budget: int | None = None,
    status: str = "passed",
) -> dict:
    paper_b0 = runtime.paper_budget(family, task) if budget is not None else None
    return {
        "schema": "acceptmoe.accuracy_cell.v2",
        "status": status,
        "protocol": {
            "storage": storage,
            "mode": "formal",
            "family": family,
            "method": method,
            "task": task,
            "budget": budget,
            "paper_b0": paper_b0,
            "matches_paper_b0": (budget == paper_b0) if budget is not None else None,
        },
        "metrics": metrics,
    }


def test_harmony_canonical_final_regression_script():
    script = ROOT / "scripts" / "engine_sglang" / "harmony_tasks" / "test_canonical_final.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "REGRESSION_PASS" in proc.stdout


def test_aggregate_results_math_and_partial_plotting(tmp_path):
    cells = tmp_path / "cells"
    agg = tmp_path / "agg"
    figs = tmp_path / "figs"
    cells.mkdir()

    # 1. HBM throughput (2 reps pooled: (1000+1000)/(5.0+3.0) = 250.0 tok/s)
    runtime.write_json(
        cells / "hbm_inst_he_sd_r1.json",
        _make_speed_cell(
            storage="hbm", mode="formal", family="instruct", method="standard",
            task="humaneval", rep=1, tokens=1000, wall_s=5.0, verify_ct=250,
        ),
    )
    runtime.write_json(
        cells / "hbm_inst_he_am_r1.json",
        _make_speed_cell(
            storage="hbm", mode="formal", family="instruct", method="acceptmoe",
            task="humaneval", rep=1, tokens=1000, wall_s=5.0, verify_ct=250,
        ),
    )
    runtime.write_json(
        cells / "hbm_inst_he_am_r2.json",
        _make_speed_cell(
            storage="hbm", mode="formal", family="instruct", method="acceptmoe",
            task="humaneval", rep=2, tokens=1000, wall_s=3.0, verify_ct=250,
        ),
    )

    # 2. Offload formal (3 reps median: [20, 40, 30] -> 30.0)
    for rep, wall in ((1, 50.0), (2, 25.0), (3, 100.0 / 3.0)):
        runtime.write_json(
            cells / f"off_inst_he_am_r{rep}.json",
            _make_speed_cell(
                storage="offload", mode="formal", family="instruct",
                method="acceptmoe", task="humaneval", rep=rep,
                tokens=1000, wall_s=wall,
            ),
        )
    runtime.write_json(
        cells / "off_inst_he_sd_r1.json",
        _make_speed_cell(
            storage="offload", mode="formal", family="instruct",
            method="standard", task="humaneval", rep=1,
            tokens=1000, wall_s=62.5,  # 16.0 tok/s
        ),
    )

    # 3. Offload mechanism cells (H2D MiB/tok, hit rate, stall share)
    mib = 1024 * 1024
    runtime.write_json(
        cells / "mech_inst_he_sd.json",
        _make_speed_cell(
            storage="offload", mode="mechanism", family="instruct",
            method="standard", task="humaneval", rep=1,
            tokens=1000, wall_s=100.0,
            diff={"bytes_h2d": 2000 * 1000 * mib, "hits": 750, "misses": 250, "fetch_stall_s": 75.0},
        ),
    )
    runtime.write_json(
        cells / "mech_inst_he_np.json",
        _make_speed_cell(
            storage="offload", mode="mechanism", family="instruct",
            method="acceptmoe-no-pruning", task="humaneval", rep=1,
            tokens=1000, wall_s=60.0,
            diff={"bytes_h2d": 1000 * 1000 * mib, "hits": 780, "misses": 220, "fetch_stall_s": 30.0},
        ),
    )
    runtime.write_json(
        cells / "mech_inst_he_am.json",
        _make_speed_cell(
            storage="offload", mode="mechanism", family="instruct",
            method="acceptmoe", task="humaneval", rep=1,
            tokens=1000, wall_s=50.0,
            diff={"bytes_h2d": 500 * 1000 * mib, "hits": 850, "misses": 150, "fetch_stall_s": 12.5},
        ),
    )

    # 4. Accuracy & budget sweep cells (including failed cell that must be ignored)
    runtime.write_json(
        cells / "acc_hbm_inst_gsm8k_am.json",
        _make_accuracy_cell(
            storage="hbm", family="instruct", method="acceptmoe", task="gsm8k",
            metrics={"exact_match,flexible-extract": 0.9553},
        ),
    )
    runtime.write_json(
        cells / "acc_hbm_inst_he_am.json",
        _make_accuracy_cell(
            storage="hbm", family="instruct", method="acceptmoe", task="humaneval",
            metrics={"pass@1,create_test": 0.9207},
        ),
    )
    runtime.write_json(
        cells / "acc_hbm_inst_he_b27.json",
        _make_accuracy_cell(
            storage="hbm", family="instruct", method="acceptmoe-fixed", task="humaneval",
            metrics={"pass@1,create_test": 0.8902}, budget=27,
        ),
    )
    runtime.write_json(
        cells / "acc_hbm_inst_he_b31.json",
        _make_accuracy_cell(
            storage="hbm", family="instruct", method="acceptmoe-fixed", task="humaneval",
            metrics={"pass@1,create_test": 0.8963}, budget=31,
        ),
    )
    runtime.write_json(
        cells / "acc_off_inst_he_sd.json",
        _make_accuracy_cell(
            storage="offload", family="instruct", method="standard", task="humaneval",
            metrics={"pass@1,create_test": 0.9329},
        ),
    )
    runtime.write_json(
        cells / "acc_failed_ignored.json",
        _make_accuracy_cell(
            storage="hbm", family="instruct", method="acceptmoe", task="mbpp",
            metrics={"pass_at_1,none": 0.10}, status="failed",
        ),
    )

    # Strict aggregation must reject partial grids
    with pytest.raises(RuntimeError, match="Incomplete"):
        aggregate_results.aggregate_directory(
            cells_dir=cells, out_dir=agg, allow_partial=False
        )

    # Partial aggregation succeeds and matches exact protocol math
    summary = aggregate_results.aggregate_directory(
        cells_dir=cells, out_dir=agg, allow_partial=True
    )
    assert summary["skipped_failed_cells"] == 1
    assert set(summary["written_files"]) == {
        "hbm_throughput.json",
        "offload_results.json",
        "main_accuracy.json",
        "budget_sweep.json",
    }

    hbm = runtime.read_json(agg / "hbm_throughput.json")
    assert hbm["throughput_by_task"]["HumanEval"]["AcceptMoE"][0] == pytest.approx(250.0)
    assert hbm["throughput_by_task"]["HumanEval"]["Standard SD"][0] == pytest.approx(200.0)
    assert hbm["reproduced_cells_count"]["hbm_speed_cells"] == 3

    off = runtime.read_json(agg / "offload_results.json")
    assert off["throughput_by_task"]["HumanEval"]["AcceptMoE"][0] == pytest.approx(30.0)
    assert off["throughput_by_task"]["HumanEval"]["Standard SD"][0] == pytest.approx(16.0)
    assert off["stall_share_of_wall_percent"]["by_model_mean"]["AcceptMoE"][0] == pytest.approx(25.0)
    assert off["model_pooled_transfer"]["Qwen3 Instruct"]["AcceptMoE"]["h2d_mib_per_output_token"] == pytest.approx(500.0)
    assert off["model_pooled_transfer"]["Qwen3 Instruct"]["AcceptMoE"]["cache_hit_rate"] == pytest.approx(0.85)

    acc = runtime.read_json(agg / "main_accuracy.json")
    col_he = acc["column_order"].index("humaneval/instruct")
    assert acc["accuracy"]["AcceptMoE"][col_he] == pytest.approx(92.07)
    assert acc["accuracy"]["AcceptMoE fixed"][col_he] == pytest.approx(89.63)
    assert acc["accuracy"]["Standard SD offload"][col_he] == pytest.approx(93.29)
    assert acc["accepted_length"]["AcceptMoE"][col_he] == pytest.approx(4.0)

    sweep = runtime.read_json(agg / "budget_sweep.json")
    he_sweep = sweep["sweeps"]["Qwen3-Instruct / HumanEval"]
    assert he_sweep["B0"] == 31
    assert he_sweep["adaptive"] == pytest.approx(0.9207)
    assert he_sweep["points"]["27"] == pytest.approx(0.8902)

    # check_reported --data-dir on partial reproduced snapshots must work cleanly
    checked = check_reported.compute(agg, assert_paper=False)
    assert checked["hbm"]["mean_pair_speedup"] == pytest.approx(1.25)
    assert checked["offload"]["mean_pair_speedup"] == pytest.approx(30.0 / 16.0)

    # plot_all_figures --data-dir works with full partial set AND with offload-only directory
    written = plot_all_figures.generate_figures(data_dir=agg, out_dir=figs, figures="all")
    for stem in ("hbm_throughput", "offload_throughput", "ablations", "residency_pruning_diagram"):
        assert stem in written
        assert (figs / f"{stem}.pdf").is_file()
        assert (figs / f"{stem}.png").is_file()

    # Offload-only data-dir (no hbm_throughput.json, no budget_sweep.json) must not crash
    off_only = tmp_path / "off_only"
    off_only.mkdir()
    (off_only / "offload_results.json").write_text(
        (agg / "offload_results.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    off_figs = tmp_path / "off_figs"
    written_off = plot_all_figures.generate_figures(
        data_dir=off_only, out_dir=off_figs, figures="all"
    )
    assert "offload_throughput" in written_off
    assert "hbm_throughput" not in written_off
    assert (off_figs / "offload_throughput.png").is_file()


def test_shadow_offload_allows_standard_without_selector_or_residency():
    raw, env = runtime.shadow_offload_configuration(
        family="instruct",
        method="standard",
        accept_rates=None,
        budget=None,
        capacity=48,
    )
    assert json.loads(raw) == {}
    assert env["ACCEPTMOE_PHYSICAL_RESIDENCY"] is None


def test_run_speed_protocol_supports_custom_subset_and_bounds():
    args = SimpleNamespace(
        storage="offload", mode="formal", n_prompts=5, max_new_tokens=64
    )
    n_p, max_toks, stats_mode, custom = run_speed.protocol(args)
    assert (n_p, max_toks, stats_mode, custom) == (5, 64, "minimum", True)

    args_default = SimpleNamespace(
        storage="offload", mode="formal", n_prompts=None, max_new_tokens=None
    )
    assert run_speed.protocol(args_default) == (20, 256, "minimum", False)

    with pytest.raises(ValueError, match="n-prompts"):
        run_speed.protocol(SimpleNamespace(
            storage="offload", mode="formal", n_prompts=51, max_new_tokens=None
        ))


def test_run_experiments_rotation_dry_run_and_quick_compare_render(tmp_path):
    args = run_experiments.parse_args([
        "--suite", "hbm-speed",
        "--instruct-model", "/path/to/model",
        "--instruct-draft", "/path/to/draft",
        "--tasks", "humaneval",
        "--repetitions", "1,2,3",
        "--out-dir", str(tmp_path / "hbm"),
        "--dry-run",
    ])
    models = run_experiments.resolve_models(args)
    jobs = run_experiments.build_jobs(args, models, tmp_path / "hbm" / "cells")
    # 3 reps x 3 methods, rotated per repetition
    assert len(jobs) == 9
    assert [j.meta["method"] for j in jobs[:3]] == ["vanilla", "standard", "acceptmoe"]
    assert [j.meta["method"] for j in jobs[3:6]] == ["standard", "acceptmoe", "vanilla"]
    assert [j.meta["method"] for j in jobs[6:9]] == ["acceptmoe", "vanilla", "standard"]

    # Quick-compare chart + summary table rendering from synthetic cells
    qc_dir = tmp_path / "qc"
    qc_cells = qc_dir / "cells"
    qc_cells.mkdir(parents=True)
    qc_args = run_experiments.parse_args([
        "--suite", "quick-compare",
        "--storage", "offload",
        "--family", "instruct",
        "--instruct-model", "/path/to/model",
        "--instruct-draft", "/path/to/draft",
        "--out-dir", str(qc_dir),
    ])
    qc_jobs = run_experiments.build_jobs(qc_args, models, qc_cells)
    assert len(qc_jobs) == 4
    mib = 1024 * 1024
    runtime.write_json(
        qc_jobs[0].output,
        _make_speed_cell(
            storage="offload", mode="formal", family="instruct", method="standard",
            task="humaneval", rep=1, tokens=1280, wall_s=64.0, verify_ct=320,
        ),
    )
    runtime.write_json(
        qc_jobs[1].output,
        _make_speed_cell(
            storage="offload", mode="mechanism", family="instruct", method="standard",
            task="humaneval", rep=1, tokens=1280, wall_s=70.0, verify_ct=320,
            diff={"bytes_h2d": 2560 * 1000 * mib, "hits": 730, "misses": 270, "fetch_stall_s": 50.0},
        ),
    )
    runtime.write_json(
        qc_jobs[2].output,
        _make_speed_cell(
            storage="offload", mode="formal", family="instruct", method="acceptmoe",
            task="humaneval", rep=1, tokens=1280, wall_s=28.0, verify_ct=320,
        ),
    )
    runtime.write_json(
        qc_jobs[3].output,
        _make_speed_cell(
            storage="offload", mode="mechanism", family="instruct", method="acceptmoe",
            task="humaneval", rep=1, tokens=1280, wall_s=31.0, verify_ct=320,
            diff={"bytes_h2d": 640 * 1000 * mib, "hits": 860, "misses": 140, "fetch_stall_s": 8.0},
        ),
    )
    qc_summary = run_experiments.render_quick_compare(qc_jobs, qc_dir)
    assert qc_summary["speedup"] == pytest.approx(64.0 / 28.0)
    assert qc_summary["h2d_reduction_percent"] == pytest.approx(75.0)
    assert (qc_dir / "quick_compare.png").is_file()
    assert (qc_dir / "quick_compare.pdf").is_file()


def test_physical_residency_prefix_pruning_exact_contract(monkeypatch):
    # Matches the exact worked example in Eq. (7): E=8, k=2, X=4,
    # S={0,1,2,3,4}, outside votes a(S)=2 (experts 5 and 6 each have 1 vote),
    # resident H={0,1,6,7}, missing C={2,3,4}, ordered by increasing demand: [4, 3, 2].
    # Expert 4 has v=2 <= a(S)=2 -> dropped; expert 3 would bring cumulative to 4 > 2 -> kept.
    monkeypatch.setenv(
        physical_residency.ENV_NAME,
        json.dumps({
            "capacity": 4, "max_swap": 8, "rank": "demand",
            "rule": "mass", "source": "shadow",
        }),
    )
    physical_residency.initialize(SimpleNamespace(method="ours"))
    try:
        from expert_offload.cache_state import LayerSlotState

        topk_mod = SimpleNamespace()
        state = LayerSlotState(8, 4)
        state.ensure([0, 1, 6, 7])
        physical_residency._STATE["shadow_caches"][id(topk_mod)] = state

        # Construct 6 tokens whose natural top-2 are:
        # a:{0,1}, b:{1,4}, c:{2,3}, d:{2,4}, e:{1,5}, f:{3,6}
        logits = torch.full((6, 8), -10.0)
        for row, pair in enumerate([(0, 1), (1, 4), (2, 3), (2, 4), (1, 5), (3, 6)]):
            logits[row, pair[0]] = 5.0
            logits[row, pair[1]] = 4.0
        keep = torch.tensor([True, True, True, True, True, False, False, False])
        demand = torch.tensor([10.0, 9.0, 8.0, 7.0, 6.0, 1.0, 1.0, 0.0])
        physical_residency.apply(topk_mod, logits, keep, top_k=2, demand=demand)
        assert keep.tolist() == [True, True, True, True, False, False, False, False]
    finally:
        physical_residency._STATE = None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("top_k", [4, 6, 8])
def test_triton_masked_and_compact_topk_matches_pytorch(top_k):
    from moe_budget.triton_selector import (
        masked_topk_softmax_from_keep,
        topk_softmax_from_shortlist,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(100 + top_k)
    T, E = 32, 128
    logits = torch.randn(T, E, generator=gen, dtype=torch.float32).to(device)
    keep = torch.zeros(E, dtype=torch.bool, device=device)
    chosen = torch.randperm(E, generator=gen)[:24].sort().values.to(device)
    keep[chosen] = True

    masked_ref = logits.masked_fill(~keep.unsqueeze(0), float("-inf"))
    ref_vals, ref_ids = torch.topk(masked_ref, top_k, dim=-1)
    ref_weights = torch.softmax(ref_vals.float(), dim=-1)

    got_masked = masked_topk_softmax_from_keep(logits, keep, top_k=top_k)
    assert torch.equal(got_masked.topk_ids.to(torch.long), ref_ids)
    assert torch.allclose(got_masked.topk_weights, ref_weights, atol=1e-5, rtol=1e-5)

    shortlist_buf = torch.zeros(E, dtype=torch.int32, device=device)
    shortlist_buf[: chosen.numel()] = chosen.to(torch.int32)
    stats = torch.tensor([chosen.numel(), top_k, chosen.numel() - top_k], dtype=torch.int32, device=device)
    got_compact = topk_softmax_from_shortlist(logits, shortlist_buf, stats, top_k=top_k)
    assert torch.equal(got_compact.topk_ids.to(torch.long), ref_ids)
    assert torch.allclose(got_compact.topk_weights, ref_weights, atol=1e-5, rtol=1e-5)
