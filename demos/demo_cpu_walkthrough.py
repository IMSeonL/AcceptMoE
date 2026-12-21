#!/usr/bin/env python3
"""Zero-GPU 5-second visual walkthrough of AcceptMoE (Eqs. 1–7).

Loads the real frozen Qwen3-Instruct calibration table (depth-5, 64-node tree),
runs our actual ``moe_budget`` selector & ``expert_offload`` LRU slot cache on
a sequence of synthetic 64-node verification blocks (E=128, k=8, X=48), prints
a side-by-side summary table, and renders ``outputs/demo_cpu_walkthrough.png``.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from expert_offload.cache_state import LayerSlotState, iter_waves  # noqa: E402
from moe_budget import physical_residency  # noqa: E402
from moe_budget.selector import (  # noqa: E402
    build_demand,
    masstk_topb_keep,
    select_experts,
)

# Depth distribution of a 64-node, depth-5 EAGLE-3 tree consistent with the
# frozen Qwen3-Instruct calibration bound (p_hat_1 = 0.1576 => E[N_1] <= 6.35).
DEPTH_COUNTS = {0: 1, 1: 6, 2: 14, 3: 16, 4: 14, 5: 13}


def make_synthetic_block(
    gen: torch.Generator,
    hot_experts: torch.Tensor,
    num_experts: int = 128,
    top_k: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic MoE verifier router logits across a 64-node tree."""
    depths = torch.tensor(
        [d for d, count in DEPTH_COUNTS.items() for _ in range(count)],
        dtype=torch.long,
    )
    T = depths.numel()
    # Base logits favor topic-coherent experts near the root and scatter wider deeper down
    logits = torch.randn(T, num_experts, generator=gen) * 0.9
    logits[:, hot_experts[:18]] += 2.6
    # Root and depth-1 stay tightly concentrated on core experts
    root_rows = torch.nonzero(depths == 0, as_tuple=True)[0]
    d1_rows = torch.nonzero(depths == 1, as_tuple=True)[0]
    logits[root_rows[:, None], hot_experts[:top_k][None, :]] += 2.2
    logits[d1_rows[:, None], hot_experts[:14][None, :]] += 1.4
    # Deeper discarded branches scatter onto diverse peripheral experts
    for idx in range(T):
        d = int(depths[idx])
        if d >= 2:
            branch_exps = torch.randint(0, num_experts, (top_k,), generator=gen)
            logits[idx, branch_exps] += 2.4 + 0.35 * d
    return logits, depths


def simulate_lru_misses(
    logits: torch.Tensor, keep_mask: torch.Tensor, top_k: int, cache: LayerSlotState
) -> tuple[int, int, int]:
    masked = logits.masked_fill(~keep_mask.unsqueeze(0), float("-inf"))
    routed_ids = torch.topk(masked, top_k, dim=-1).indices
    token_experts = [set(row) for row in routed_ids.tolist()]
    active_union = len(set().union(*token_experts))
    misses = 0
    hits = 0
    for _lo, _hi, wave in iter_waves(token_experts, cache.X):
        before = set(e for e, s in enumerate(cache.expert_to_slot) if s >= 0)
        assignments = cache.ensure(wave)
        misses += len(assignments)
        hits += sum(1 for e in wave if e in before)
    return active_union, misses, hits


def main() -> int:
    parser = argparse.ArgumentParser(description="AcceptMoE zero-GPU walkthrough.")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--capacity", type=int, default=48)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "demo_cpu_walkthrough.png"))
    args = parser.parse_args()

    cal_path = ROOT / "data" / "calibration" / "qwen3_instruct_tree_5_10_64.json"
    accept_rates = json.loads(cal_path.read_text(encoding="utf-8"))
    E, k, X = 128, 8, int(args.capacity)
    EXPERT_MIB = 9_437_184 / (1024 ** 2)  # Qwen3-30B-A3B BF16 expert = 9.0 MiB

    gen = torch.Generator().manual_seed(2027)
    hot_experts = torch.randperm(E, generator=gen)

    caches = {
        "Standard SD": LayerSlotState(E, X),
        "MoE-Spec-B (B=31)": LayerSlotState(E, X),
        "AcceptMoE (no pruning)": LayerSlotState(E, X),
        "AcceptMoE (with pruning)": LayerSlotState(E, X),
    }
    history = {name: {"union": [], "misses": [], "hits": []} for name in caches}

    # Initialize shadow residency tracker with our exact Eq. (7) module
    import os
    os.environ[physical_residency.ENV_NAME] = json.dumps({
        "capacity": X, "max_swap": E, "rank": "demand", "rule": "mass", "source": "shadow",
    })
    physical_residency.initialize(SimpleNamespace(method="ours"))
    topk_mod = SimpleNamespace()

    try:
        for step in range(args.steps):
            # Mild topic drift every 4 verification steps
            if step > 0 and step % 4 == 0:
                hot_experts = torch.roll(hot_experts, shifts=6)
            logits, depths = make_synthetic_block(gen, hot_experts, E, k)
            probs = torch.softmax(logits, dim=-1)

            # 1. Standard SD (natural routing)
            keep_sd = torch.ones(E, dtype=torch.bool)
            u, m, h = simulate_lru_misses(logits, keep_sd, k, caches["Standard SD"])
            history["Standard SD"]["union"].append(u)
            history["Standard SD"]["misses"].append(m)
            history["Standard SD"]["hits"].append(h)

            # 2. MoE-Spec-B (B=31, top-k restricted mass)
            keep_ms = masstk_topb_keep(
                logits, top_k=k, b=31,
                mass_buffer=torch.zeros(E), keep_buffer=torch.zeros(E, dtype=torch.bool),
                renorm=False,
            )
            u, m, h = simulate_lru_misses(logits, keep_ms, k, caches["MoE-Spec-B (B=31)"])
            history["MoE-Spec-B (B=31)"]["union"].append(u)
            history["MoE-Spec-B (B=31)"]["misses"].append(m)
            history["MoE-Spec-B (B=31)"]["hits"].append(h)

            # 3. AcceptMoE (no pruning)
            sel = select_experts(
                probs, depths, accept_rates=accept_rates, beta=0.5, k=k,
                target_tau=0.7, auto_b_rule="effective_rank",
                anchor_depths=(0,), normalize_mode="dn_sqrt",
                demand_score_mode="topk_softmax",
            )
            keep_am = torch.zeros(E, dtype=torch.bool)
            keep_am[sel.shortlist] = True
            u, m, h = simulate_lru_misses(logits, keep_am, k, caches["AcceptMoE (no pruning)"])
            history["AcceptMoE (no pruning)"]["union"].append(u)
            history["AcceptMoE (no pruning)"]["misses"].append(m)
            history["AcceptMoE (no pruning)"]["hits"].append(h)

            # 4. AcceptMoE (with Eq. 7 residency-aware pruning)
            keep_pruned = keep_am.clone()
            demand = build_demand(
                probs, depths, accept_rates, beta=0.5, k=k,
                normalize_mode="dn_sqrt", demand_score_mode="topk_softmax",
            )
            # Clone pre-step cache state for Eq. (7) pruning, then run exact multi-wave
            # LRU accounting on the pruned mask via simulate_lru_misses.
            pruned_cache = caches["AcceptMoE (with pruning)"]
            shadow_copy = copy.deepcopy(pruned_cache)
            physical_residency._STATE["shadow_caches"][id(topk_mod)] = shadow_copy
            physical_residency.apply(topk_mod, logits, keep_pruned, top_k=k, demand=demand)
            u_p, misses_p, hits_p = simulate_lru_misses(logits, keep_pruned, k, pruned_cache)
            history["AcceptMoE (with pruning)"]["union"].append(u_p)
            history["AcceptMoE (with pruning)"]["misses"].append(misses_p)
            history["AcceptMoE (with pruning)"]["hits"].append(hits_p)
    finally:
        physical_residency._STATE = None

    print(
        f"\n=== AcceptMoE Zero-GPU Educational Walkthrough "
        f"(synthetic 64-node router logits, {args.steps} blocks, "
        f"E={E}, k={k}, X={X}) ==="
    )
    print(
        "Note: CPU-only simulation using frozen Qwen3-Instruct calibration "
        "rates; no LLM weights are loaded."
    )
    print(f"{'Method':28s} | {'Mean |S|':>8s} | {'Total Misses':>12s} | {'Est. H2D (MiB)':>14s} | {'Hit Rate':>8s}")
    print("-" * 82)
    for name, stats in history.items():
        mean_u = sum(stats["union"]) / len(stats["union"])
        tot_m = sum(stats["misses"])
        tot_h = sum(stats["hits"])
        hit_r = 100.0 * tot_h / max(1, tot_m + tot_h)
        h2d_mib = tot_m * EXPERT_MIB
        print(f"{name:28s} | {mean_u:8.1f} | {tot_m:12d} | {h2d_mib:14.1f} | {hit_r:7.1f}%")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), dpi=200)
        steps = np.arange(1, args.steps + 1)
        palette = {
            "Standard SD": "#E07A5F",
            "MoE-Spec-B (B=31)": "#6B7280",
            "AcceptMoE (no pruning)": "#8E7CC3",
            "AcceptMoE (with pruning)": "#1B7F74",
        }
        for name, stats in history.items():
            c = palette[name]
            axes[0].plot(steps, stats["union"], marker="o", ms=4, lw=1.8, color=c, label=name)
            axes[1].plot(steps, np.cumsum(stats["misses"]) * EXPERT_MIB, marker="s", ms=3.5, lw=1.8, color=c)

        axes[0].axhline(X, color="#17212B", ls="--", lw=1.0, label=f"GPU pool X={X}")
        axes[0].set_title("(a) Activated Experts per Block", fontsize=9.5, fontweight="bold")
        axes[0].set_xlabel("Verification step")
        axes[0].set_ylabel("Distinct experts")
        axes[0].grid(True, alpha=0.3)

        axes[1].set_title("(b) Cumulative H2D Traffic (1 Layer)", fontsize=9.5, fontweight="bold")
        axes[1].set_xlabel("Verification step")
        axes[1].set_ylabel("Cumulative H2D (MiB)")
        axes[1].grid(True, alpha=0.3)

        names = list(history.keys())
        short_names = ["Standard\nSD", "MoE-Spec\n(B=31)", "AcceptMoE\n(no prune)", "AcceptMoE\n(+prune)"]
        hit_rates = [
            100.0 * sum(history[n]["hits"]) / max(1, sum(history[n]["hits"]) + sum(history[n]["misses"]))
            for n in names
        ]
        bars = axes[2].bar(short_names, hit_rates, color=[palette[n] for n in names],
                           edgecolor="black", linewidth=0.7)
        axes[2].tick_params(axis="x", labelsize=7.4)
        for bar, val in zip(bars, hit_rates):
            axes[2].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%",
                         ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        axes[2].set_ylim(0, 105)
        axes[2].set_title("(c) Expert Cache Hit Rate", fontsize=9.5, fontweight="bold")
        axes[2].set_ylabel("Hit rate (%)")
        axes[2].grid(True, axis="y", alpha=0.3)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
                   bbox_to_anchor=(0.5, 1.03), fontsize=8.0)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", dpi=200)
        plt.close(fig)
        print(f"\nSaved visual walkthrough to {out_path}")
    except ImportError:
        print("\n(matplotlib not installed; skipping PNG plot — install with `pip install .[viz]`)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
