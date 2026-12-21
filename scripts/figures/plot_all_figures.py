#!/usr/bin/env python3
"""Regenerate AcceptMoE paper figures from archived (data/reported/) or reproduced JSONs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "reported"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from plotstyle import (  # noqa: E402
    COLORS,
    COLUMN_WIDTH,
    TEXT_WIDTH,
    bar_group,
    figure_legend,
    panel_title,
    style_axis,
    use_paper_style,
)

TASKS = ["GSM8K", "MATH500", "HumanEval", "MBPP"]
MODELS = ["Qwen3-Instruct", "Qwen3-Coder", "GPT-OSS-120B"]
METHODS = ["Vanilla AR", "Standard SD", "AcceptMoE"]
METHOD_COLORS = [COLORS["ar"], COLORS["sd"], COLORS["ours"]]
BAR_WIDTH = 0.26

SERIES = ["#2A9D8F", "#4C78A8", "#E9A05C", "#8C6BB1", "#6B7280"]
MARKERS = ["o", "s", "^", "D", "v"]
MODEL_SHORT_LABELS = {
    "Qwen3 Instruct": "Qwen3\nInstruct",
    "Qwen3-Instruct": "Qwen3\nInstruct",
    "Qwen3 Coder": "Qwen3\nCoder",
    "Qwen3-Coder": "Qwen3\nCoder",
    "GPT-OSS 120B": "GPT-OSS\n120B",
    "GPT-OSS-120B": "GPT-OSS\n120B",
}
OFF, ON = "AcceptMoE (no pruning)", "AcceptMoE"
LABEL_KW = dict(fontsize=6.6, fontweight="semibold")
TICK_KW = dict(labelsize=6.2, width=0.6, length=2.2, color="#3F444A")


def load_json_optional(data_dir: Path, name: str) -> dict | None:
    path = Path(data_dir) / name
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def save_both(fig, out_dir: Path, stem: str, *, dpi: int = 300, tight: bool = True) -> None:
    kwargs = {"bbox_inches": "tight", "pad_inches": 0.015} if tight else {}
    fig.savefig(out_dir / f"{stem}.pdf", **kwargs)
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi, **kwargs)
    plt.close(fig)


def speedup_label(ax, x_ref, h_ref, x_ours, h_ours, speedup, *, offset):
    label_y = h_ours + 1.3 * offset
    ax.annotate(
        "",
        xy=(x_ours - 0.16, label_y + 2.6 * offset),
        xytext=(x_ref, h_ref + 0.6 * offset),
        arrowprops=dict(
            arrowstyle="->,head_length=0.4,head_width=0.42",
            color=COLORS["arrow"],
            linewidth=0.7,
            shrinkA=0.0,
            shrinkB=0.0,
            connectionstyle="arc3,rad=-0.35",
            mutation_scale=5.0,
        ),
        annotation_clip=False,
    )
    ax.annotate(
        f"{speedup:.2f}×",
        xy=(x_ours, label_y),
        ha="center",
        va="bottom",
        color=COLORS["arrow"],
        fontsize=5.9,
        fontweight="bold",
        annotation_clip=False,
    )


def _extract_throughput_matrix(payload: dict) -> tuple[list[str], list[str], list[str], dict]:
    """Extract present models, tasks, methods, and per-model arrays (handling partial data)."""
    raw_models = payload.get("model_order") or MODELS
    by_task = payload.get("throughput_by_task") or {}
    tasks_present = [t for t in TASKS if t in by_task]
    if not tasks_present:
        return [], [], [], {}

    # Identify models and methods that have at least one numeric value
    methods_present = []
    for method in METHODS:
        has_any = any(
            v is not None
            for t in tasks_present
            for v in (by_task[t].get(method) or [])
        )
        if has_any:
            methods_present.append(method)

    models_present: list[tuple[int, str]] = []
    for idx, raw_name in enumerate(raw_models):
        has_any = any(
            idx < len(by_task[t].get(method) or [])
            and (by_task[t].get(method) or [])[idx] is not None
            for t in tasks_present
            for method in methods_present
        )
        if has_any:
            # Display canonical hyphenated title matching Figures 2-3
            display = raw_name.replace(" ", "-")
            if display == "GPT-OSS-120B":
                display = "GPT-OSS-120B"
            models_present.append((idx, display))

    per_model: dict[str, dict[str, list[float | None]]] = {}
    for idx, display in models_present:
        per_model[display] = {}
        for method in methods_present:
            series = []
            for t in tasks_present:
                arr = by_task[t].get(method) or []
                val = arr[idx] if idx < len(arr) else None
                series.append(None if val is None else float(val))
            per_model[display][method] = series
    return [d for _, d in models_present], tasks_present, methods_present, per_model


def _auto_ylim(max_val: float, default_ylim: tuple[float, float], default_yticks: list[float]):
    if max_val <= default_ylim[1] * 0.92:
        return default_ylim, default_yticks, (default_ylim[1] / 60.0)
    top = float(math.ceil((max_val * 1.28) / 20.0) * 20.0)
    step = top / 3.0
    if step >= 50:
        step = float(math.ceil(step / 50.0) * 50.0)
    elif step >= 10:
        step = float(math.ceil(step / 10.0) * 10.0)
    else:
        step = max(5.0, float(math.ceil(step / 5.0) * 5.0))
    top = step * 3.0
    ticks = [0.0, step, 2.0 * step, top]
    return (0.0, top), ticks, top / 60.0


def plot_throughput(
    payload: dict,
    *,
    ylim: tuple[float, float],
    yticks: list[float],
    label_offset: float,
    out_dir: Path,
    stem: str,
) -> bool:
    models_present, tasks_present, methods_present, per_model = _extract_throughput_matrix(payload)
    if not models_present or not tasks_present or not methods_present:
        return False

    all_vals = [
        v
        for m in models_present
        for meth in methods_present
        for v in per_model[m][meth]
        if v is not None
    ]
    if not all_vals:
        return False

    full_grid = (
        len(models_present) == len(MODELS)
        and len(tasks_present) == len(TASKS)
        and len(methods_present) == len(METHODS)
    )
    if full_grid and max(all_vals) <= ylim[1]:
        use_ylim, use_yticks, use_offset = ylim, yticks, label_offset
    else:
        use_ylim, use_yticks, use_offset = _auto_ylim(max(all_vals), ylim, yticks)

    fig_h = 2.62 if len(models_present) == 3 else max(1.35, 0.98 * len(models_present))
    fig, axes_raw = plt.subplots(
        len(models_present), 1, figsize=(COLUMN_WIDTH, fig_h), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes_raw)
    x = np.arange(len(tasks_present))
    color_map = dict(zip(METHODS, METHOD_COLORS))
    n_m = len(methods_present)
    width = BAR_WIDTH if n_m == 3 else 0.30

    for ax, model in zip(axes, models_present):
        vals = per_model[model]
        x_by_method: dict[str, np.ndarray] = {}
        for j, method in enumerate(methods_present):
            offset_x = (j - (n_m - 1) / 2.0) * width
            pos = x + offset_x
            x_by_method[method] = pos
            heights = np.asarray(
                [0.0 if v is None else v for v in vals[method]], dtype=float
            )
            bar_group(ax, pos, heights, width, color_map[method], label=method)
        if "Standard SD" in vals and "AcceptMoE" in vals:
            sd = vals["Standard SD"]
            ours = vals["AcceptMoE"]
            for t_idx in range(len(tasks_present)):
                if (
                    sd[t_idx] is not None
                    and ours[t_idx] is not None
                    and sd[t_idx] > 0.0
                ):
                    speedup_label(
                        ax,
                        x_by_method["Standard SD"][t_idx],
                        sd[t_idx],
                        x_by_method["AcceptMoE"][t_idx],
                        ours[t_idx],
                        ours[t_idx] / sd[t_idx],
                        offset=use_offset,
                    )
        panel_title(ax, model)
        style_axis(ax, ylim=use_ylim, yticks=use_yticks)

    axes[-1].set_xticks(x, tasks_present)
    axes[-1].set_xlim(-0.55, len(tasks_present) - 0.45)
    fig.supylabel("Output throughput (tok/s)", x=0.015, fontsize=7.0)
    handles, labels = axes[0].get_legend_handles_labels()
    figure_legend(fig, handles, labels, ncol=len(methods_present), y=1.005)
    bottom = 0.105 if len(models_present) == 3 else 0.16
    top = 0.895 if len(models_present) == 3 else 0.84
    fig.subplots_adjust(left=0.125, right=0.995, bottom=bottom, top=top, hspace=0.36)
    save_both(fig, out_dir, stem)
    return True


def _has_stall_data(offload: dict | None) -> bool:
    if not offload:
        return False
    stall = (offload.get("stall_share_of_wall_percent") or {}).get("by_model_mean") or {}
    return any(any(v is not None for v in (stall.get(k) or [])) for k in METHODS)


def _has_pruning_transfer_data(offload: dict | None) -> bool:
    if not offload:
        return False
    pooled = offload.get("model_pooled_transfer") or {}
    models = offload.get("model_order") or []
    return any(
        OFF in (pooled.get(m) or {}) and ON in (pooled.get(m) or {})
        for m in models
    )


def _has_sweep_data(sweep: dict | None) -> bool:
    if not sweep:
        return False
    sweeps = sweep.get("sweeps") or {}
    return any(bool((entry or {}).get("points")) for entry in sweeps.values())


def _draw_stall_panel(ax, offload: dict) -> None:
    stall = offload["stall_share_of_wall_percent"]["by_model_mean"]
    models = offload.get("model_order") or ["Qwen3 Instruct", "Qwen3 Coder", "GPT-OSS 120B"]
    present_idx = [
        i for i in range(len(models))
        if any(
            i < len(stall.get(k) or []) and (stall.get(k) or [])[i] is not None
            for k in METHODS
        )
    ]
    x = np.arange(len(present_idx))
    labels = [MODEL_SHORT_LABELS.get(models[i], models[i]) for i in present_idx]
    active_methods = [
        (k, c) for k, c in zip(METHODS, METHOD_COLORS)
        if any(
            i < len(stall.get(k) or []) and (stall.get(k) or [])[i] is not None
            for i in present_idx
        )
    ]
    n_m = len(active_methods)
    width = 0.27 if n_m == 3 else 0.32
    for j, (key, color) in enumerate(active_methods):
        arr = stall.get(key) or []
        vals = [0.0 if (i >= len(arr) or arr[i] is None) else float(arr[i]) for i in present_idx]
        bar_group(ax, x + (j - (n_m - 1) / 2.0) * width, vals, width, color, label=key)
    ax.set_ylabel("Fetch stall (% of wall)", **LABEL_KW)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.6, max(0, len(present_idx) - 1) + 0.6)
    style_axis(ax, ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    ax.tick_params(axis="both", **TICK_KW)
    ax.legend(loc="upper right", fontsize=5.3, frameon=False, borderpad=0.15,
              labelspacing=0.16, handlelength=0.95, handletextpad=0.32, borderaxespad=0.05)
    panel_title(ax, "(a) Time lost to expert fetches")


def _draw_sweep_panel(ax, sweep: dict) -> None:
    short = {"Qwen3-Instruct": "Inst.", "Qwen3-Coder": "Coder", "GPT-OSS-120B": "OSS"}
    handles = []
    has_adaptive = False
    for idx, (name, entry) in enumerate((sweep.get("sweeps") or {}).items()):
        pts = entry.get("points") or {}
        if not pts:
            continue
        parts = [p.strip() for p in name.split("/")]
        model, task = (parts[0], parts[1]) if len(parts) == 2 else (name, "")
        color, marker = SERIES[idx % 5], MARKERS[idx % 5]
        budgets = [b for b in sorted(int(b) for b in pts) if b <= 42]
        if not budgets:
            budgets = sorted(int(b) for b in pts)
        scores = [100.0 * float(pts[str(b)]) for b in budgets]
        ax.plot(budgets, scores, color=color, marker=marker, markersize=2.6,
                markerfacecolor="white", markeredgecolor=color, markeredgewidth=0.8,
                linewidth=1.0, zorder=3)
        if entry.get("B0") is not None and entry.get("adaptive") is not None:
            has_adaptive = True
            ax.plot([entry["B0"]], [100.0 * float(entry["adaptive"])], marker="*",
                    markersize=6.5, color=color, markeredgecolor="black",
                    markeredgewidth=0.4, linestyle="none", zorder=5)
        lbl = f"{short.get(model, model)}/{task}" if task else model
        handles.append(Line2D([], [], color=color, marker=marker, markersize=2.6,
                              markerfacecolor="white", markeredgecolor=color,
                              markeredgewidth=0.8, linewidth=1.0, label=lbl))
    if has_adaptive:
        handles.append(Line2D([], [], color="white", marker="*", markersize=6.5,
                              markeredgecolor="black", markeredgewidth=0.4,
                              linestyle="none", label="Self-sized $B_0$"))
    ax.set_xlabel("Fixed expert budget $B$", **LABEL_KW)
    ax.set_ylabel("Accuracy (%)", **LABEL_KW)
    ax.set_xlim(7.5, 42.5)
    ax.set_xticks([8, 16, 24, 32, 40])
    style_axis(ax, ylim=(0, 100), yticks=[0, 25, 50, 75, 100], boxed=True)
    ax.tick_params(axis="both", **TICK_KW)
    leg = ax.legend(handles=handles, loc="lower right", fontsize=5.2, frameon=True,
                    borderpad=0.3, labelspacing=0.18, handlelength=1.2,
                    handletextpad=0.35, borderaxespad=0.3)
    leg.get_frame().set_edgecolor("black")
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_linewidth(0.45)
    leg.set_zorder(6)
    panel_title(ax, "(b) Self-sizing vs a tuned budget")


def _draw_pruning_panels(ax_h2d, ax_hit, offload: dict) -> None:
    pooled = offload["model_pooled_transfer"]
    models = [
        m for m in (offload.get("model_order") or [])
        if OFF in (pooled.get(m) or {}) and ON in (pooled.get(m) or {})
    ]
    labels = [MODEL_SHORT_LABELS.get(m, m) for m in models]
    x = np.arange(len(models))
    for j, (key, label, color) in enumerate([
        (OFF, "pruning off", COLORS["ablated"]), (ON, "pruning on", COLORS["ours"])
    ]):
        heights = [pooled[m][key]["h2d_mib_per_output_token"] for m in models]
        bar_group(ax_h2d, x + (j - 0.5) * 0.32, heights, 0.32, color, label=label)
    for i, model in enumerate(models):
        off_v = pooled[model][OFF]["h2d_mib_per_output_token"]
        on_v = pooled[model][ON]["h2d_mib_per_output_token"]
        ax_h2d.annotate("", xy=(x[i] + 0.20, on_v + 40), xytext=(x[i] + 0.10, off_v + 55),
                        arrowprops=dict(arrowstyle="->,head_length=0.4,head_width=0.42",
                                        color=COLORS["arrow"], linewidth=0.7, shrinkA=0.0,
                                        shrinkB=0.0, connectionstyle="arc3,rad=-0.38",
                                        mutation_scale=5.0),
                        annotation_clip=False)
        ax_h2d.annotate(f"{100.0 * (on_v / off_v - 1.0):.1f}%", xy=(x[i] - 0.06, off_v + 70),
                        ha="center", va="bottom", color=COLORS["arrow"],
                        fontsize=5.8, fontweight="bold", annotation_clip=False)
    ax_h2d.set_ylabel("H2D (MiB / token)", **LABEL_KW)
    ax_h2d.set_xticks(x, labels)
    ax_h2d.set_xlim(-0.6, len(models) - 0.4)
    style_axis(ax_h2d, ylim=(0, 1500), yticks=[0, 500, 1000, 1500])
    ax_h2d.tick_params(axis="both", **TICK_KW)
    ax_h2d.legend(loc="upper right", fontsize=5.4, frameon=False, borderpad=0.15,
                  labelspacing=0.18, handlelength=0.95, handletextpad=0.32, borderaxespad=0.05)
    panel_title(ax_h2d, "(c) Expert-weight traffic")

    for i, model in enumerate(models):
        off_v = 100.0 * pooled[model][OFF]["cache_hit_rate"]
        on_v = 100.0 * pooled[model][ON]["cache_hit_rate"]
        ax_hit.annotate("", xy=(x[i], on_v), xytext=(x[i], off_v),
                        arrowprops=dict(arrowstyle="->,head_length=0.4,head_width=0.42",
                                        color=COLORS["arrow"], linewidth=1.0,
                                        shrinkA=1.5, shrinkB=2.5, mutation_scale=6.0),
                        zorder=3)
        ax_hit.plot([x[i]], [off_v], marker="o", markersize=4.2, color=COLORS["ablated"],
                    markeredgecolor="black", markeredgewidth=0.45, linestyle="none", zorder=4)
        ax_hit.plot([x[i]], [on_v], marker="o", markersize=4.2, color=COLORS["ours"],
                    markeredgecolor="black", markeredgewidth=0.45, linestyle="none", zorder=5)
        ax_hit.annotate(f"+{on_v - off_v:.1f} pp", xy=(x[i] + 0.13, (off_v + on_v) / 2.0),
                        ha="left", va="center", color=COLORS["arrow"],
                        fontsize=5.8, fontweight="bold", annotation_clip=False)
    handles = [
        Line2D([], [], marker="o", markersize=4.2, linestyle="none", color=COLORS["ablated"],
               markeredgecolor="black", markeredgewidth=0.45, label="pruning off"),
        Line2D([], [], marker="o", markersize=4.2, linestyle="none", color=COLORS["ours"],
               markeredgecolor="black", markeredgewidth=0.45, label="pruning on"),
    ]
    ax_hit.set_ylabel("Expert cache hit rate (%)", **LABEL_KW)
    ax_hit.set_xticks(x, labels)
    ax_hit.set_xlim(-0.5, len(models) - 0.15)
    style_axis(ax_hit, ylim=(72, 92), yticks=[75, 80, 85, 90], boxed=True)
    ax_hit.tick_params(axis="both", **TICK_KW)
    ax_hit.legend(handles=handles, loc="lower left", fontsize=5.4, frameon=False,
                  borderpad=0.15, labelspacing=0.18, handlelength=0.8,
                  handletextpad=0.3, borderaxespad=0.15)
    panel_title(ax_hit, "(d) Expert cache hit rate")


def plot_ablations(offload: dict | None, sweep: dict | None, out_dir: Path) -> bool:
    has_stall = _has_stall_data(offload)
    has_sweep = _has_sweep_data(sweep)
    has_prune = _has_pruning_transfer_data(offload)
    if not (has_stall or has_sweep or has_prune):
        return False

    # Full 4-panel paper layout when all data are available
    if has_stall and has_sweep and has_prune:
        fig, axes = plt.subplots(
            1, 4, figsize=(TEXT_WIDTH, 1.72),
            gridspec_kw={"width_ratios": [1.0, 1.34, 1.0, 1.0], "wspace": 0.40},
        )
        _draw_stall_panel(axes[0], offload)
        _draw_sweep_panel(axes[1], sweep)
        _draw_pruning_panels(axes[2], axes[3], offload)
        fig.subplots_adjust(left=0.050, right=0.998, bottom=0.235, top=0.885)
        save_both(fig, out_dir, "ablations", tight=False)
        return True

    # Partial-data graceful layout
    panels: list[tuple[str, float]] = []
    if has_stall:
        panels.append(("stall", 1.0))
    if has_sweep:
        panels.append(("sweep", 1.34))
    if has_prune:
        panels.append(("h2d", 1.0))
        panels.append(("hit", 1.0))
    width_in = max(2.6, TEXT_WIDTH * (sum(r for _, r in panels) / 4.34))
    fig, axes_raw = plt.subplots(
        1, len(panels), figsize=(width_in, 1.85),
        gridspec_kw={"width_ratios": [r for _, r in panels], "wspace": 0.42},
    )
    axes = np.atleast_1d(axes_raw)
    idx_map = {kind: axes[i] for i, (kind, _) in enumerate(panels)}
    if has_stall:
        _draw_stall_panel(idx_map["stall"], offload)
    if has_sweep:
        _draw_sweep_panel(idx_map["sweep"], sweep)
    if has_prune:
        _draw_pruning_panels(idx_map["h2d"], idx_map["hit"], offload)
    save_both(fig, out_dir, "ablations", tight=True)
    return True


def plot_residency_pruning_diagram(out_dir: Path) -> bool:
    r"""Mathematically verified schematic of Eq. (7) residency-aware prefix pruning.

    Worked example (E=8, k=2, X=4):
      Natural top-2 per token:
        a: {E1, E2}, b: {E2, E5}, c: {E3, E4}, d: {E3, E5}, e: {E2, E6}, f: {E4, E7}
      Self-sized set S = {E1, E2, E3, E4, E5} (|S| = 5).
      Outside S: v_{E6} = 1 (token e), v_{E7} = 1 (token f), v_{E8} = 0
        => removal allowance a(S) = 1 + 1 = 2.
      Current GPU resident set H = {E1, E2, E7, E8}.
      Nonresident members of S: C = S \ H = {E3, E4, E5}.
      Ordered by increasing demand u_e: pi = (E5, E4, E3) with votes v = (2, 2, 2).
      Prefix m=1: v_{E5} = 2 <= a(S) = 2 and |S|-1 = 4 >= k=2 (FEASIBLE).
      Prefix m=2: v_{E5} + v_{E4} = 4 > a(S) = 2 (EXCEEDS ALLOWANCE).
      Therefore m* = 1, D* = {E5}, S' = {E1, E2, E3, E4}.
      Only E3 and E4 are fetched (evicting LRU E7, E8); E5 is skipped and tokens
      b, d reroute within S'.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=1.4, ls="-", r=0.12, z=2):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0.04,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        )
        ax.add_patch(p)

    ax.text(5.0, 6.12, "Residency-Aware Prefix Pruning (Eq. 7 — Verified Example: $E{=}8, k{=}2, X{=}4$)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#17212B")

    box(0.25, 3.65, 5.75, 2.05, "#F6F8FA", "#8B95A1", lw=1.2, r=0.14, z=1)
    ax.text(0.45, 5.54, r"Self-sized set $S = \{E_1,\dots,E_5\}$ ($|S|=5$, ordered by decreasing $u_e$)",
            fontsize=8.2, fontweight="bold", color="#17212B", va="center")
    box(6.25, 3.65, 3.50, 2.05, "#FFFDF9", "#CBD3D9", lw=1.0, ls="--", r=0.14, z=1)
    ax.text(6.42, 5.54, r"Outside $S$: $a(S)=\sum_{e\notin S} v_e = 2$",
            fontsize=8.2, fontweight="bold", color="#5C6773", va="center")

    box(6.35, 3.80, 1.55, 0.34, "#87CAC4", "#1B7F74", lw=1.0, r=0.07, z=3)
    ax.text(7.12, 3.97, "Resident ($\\mathcal{H}$)", ha="center", va="center", fontsize=7.0, color="#17212B")
    box(8.08, 3.80, 1.55, 0.34, "#F5C27A", "#A86214", lw=1.0, r=0.07, z=3)
    ax.text(8.85, 3.97, "Nonresident", ha="center", va="center", fontsize=7.0, color="#17212B")

    experts = [
        ("E_1", 0.50, True,  ["a"],      "Keep (HBM)"),
        ("E_2", 1.58, True,  ["a","b","e"], "Keep (HBM)"),
        ("E_3", 2.75, False, ["c","d"],  "Load"),
        ("E_4", 3.83, False, ["c","f"],  "Load"),
        ("E_5", 4.95, False, ["b","d"],  "Pruned (D*)"),
        ("E_6", 6.45, False, ["e"],      "v=1"),
        ("E_7", 7.55, True,  ["f"],      "v=1"),
        ("E_8", 8.65, True,  [],         "v=0"),
    ]
    for label, x0, res, toks, tag in experts:
        fc = "#87CAC4" if res else "#F5C27A"
        ec = "#1B7F74" if res else "#A86214"
        if label == "E_5":
            fc, ec = "#F7D4D1", "#C0392B"
        box(x0, 4.30, 0.88, 0.72, fc, ec, lw=1.5, r=0.10, z=3)
        ax.text(x0 + 0.44, 4.74, rf"${label}$", ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#17212B", zorder=4)
        ax.text(x0 + 0.44, 4.44, f"v={len(toks)}", ha="center", va="center",
                fontsize=7.0, color="#374151", zorder=4)
        ax.text(x0 + 0.44, 3.97 if x0 < 6.1 else 4.13,
                tag if x0 < 6.1 else "", ha="center", va="center",
                fontsize=6.6, fontweight="bold" if label == "E_5" else "normal",
                color="#C0392B" if label == "E_5" else "#374151", zorder=4)
        for ti, tok in enumerate(toks):
            tx = x0 + 0.44 + (ti - (len(toks) - 1) / 2.0) * 0.28
            ax.scatter([tx], [5.17], s=105, color="#5B4B9E" if tok in ("a","b","c") else "#9B8CD6",
                       edgecolors="#2D235C", linewidths=0.7, zorder=5)
            ax.text(tx, 5.17, tok, ha="center", va="center", fontsize=6.8,
                    color="white", fontweight="bold", zorder=6)

    ax.plot([2.57, 2.57], [3.78, 5.36], ls="--", color="#9BA3AB", lw=1.0, zorder=2)
    ax.plot([4.82, 4.82], [3.78, 5.36], ls="--", color="#C0392B", lw=1.0, zorder=2)

    box(0.25, 0.35, 4.55, 2.95, "#F9FAFB", "#CBD3D9", lw=1.1, r=0.14, z=1)
    ax.text(0.42, 3.05, r"1. Utility-Ordered Prefix over $C = S \setminus \mathcal{H}$",
            fontsize=8.0, fontweight="bold", color="#17212B")
    ax.text(0.42, 2.60, r"$m^\star = \max\{m : \sum_{j=1}^{m} v_{\pi(j)} \leq a(S),\; |S|-m \geq k\}$",
            fontsize=8.1, color="#17212B")
    ax.text(0.42, 2.13, r"Nonresident order (low $\to$ high $u_e$): $\pi = (E_5, E_4, E_3)$",
            fontsize=7.3, color="#374151")
    ax.text(0.42, 1.73, r"$\bullet\; m=1\ (E_5):\; v_{E_5}=2 \leq a(S)=2,\; 5-1=4 \geq 2\;\; \checkmark$",
            fontsize=7.3, color="#1B7F74", fontweight="bold")
    ax.text(0.42, 1.36, r"$\bullet\; m=2\ (E_5,E_4):\; v_{E_5}+v_{E_4}=4 > 2\;\; \times$",
            fontsize=7.3, color="#C0392B")
    ax.text(0.42, 0.92, r"Result: $D^\star = \{E_5\},\;\; S' = \{E_1, E_2, E_3, E_4\}$",
            fontsize=7.9, fontweight="bold", color="#17212B")
    ax.text(0.42, 0.55, r"Saves 1 H2D transfer ($E_5$ never loaded into GPU slots).",
            fontsize=7.0, color="#5C6773")

    box(5.00, 0.35, 4.75, 2.95, "#F9FAFB", "#CBD3D9", lw=1.1, r=0.14, z=1)
    ax.text(5.18, 3.05, "2. LRU Slot-Cache Update & Constrained Routing",
            fontsize=7.9, fontweight="bold", color="#17212B")
    ax.text(5.18, 2.66, r"Cache before: $\{E_1, E_2, E_7, E_8\}$  $\rightarrow$  evict $E_7, E_8$, load $E_3, E_4$",
            fontsize=6.9, color="#374151")
    ax.text(5.18, 2.34, r"Cache after:  $\{E_1, E_2, E_3, E_4\}$ (fits $X=4$ in 1 wave)",
            fontsize=6.9, color="#1B7F74", fontweight="bold")

    rows = [
        ("a", "E1, E2", "E1, E2", False),
        ("b", "E2, E5", "E2, E1 (E5 pruned)", True),
        ("c", "E3, E4", "E3, E4", False),
        ("d", "E3, E5", "E3, E4 (E5 pruned)", True),
        ("e", "E2, E6", "E2, E4 (E6 ∉ S)", True),
        ("f", "E4, E7", "E4, E3 (E7 ∉ S)", True),
    ]
    ax.text(5.20, 1.98, "Tok  Natural top-2   Routed inside S'",
            fontsize=6.6, fontweight="bold", family="monospace", color="#17212B")
    for idx, (tok, nat, routed, changed) in enumerate(rows):
        y = 1.72 - idx * 0.24
        col = "#C0392B" if changed else "#17212B"
        ax.text(5.20, y, f" {tok}    {nat:<12s}    {routed}",
                fontsize=6.4, family="monospace", color=col)

    save_both(fig, out_dir, "residency_pruning_diagram")
    return True


def generate_figures(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = ROOT / "outputs" / "figures",
    figures: str = "all",
) -> list[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_paper_style()

    hbm = load_json_optional(data_dir, "hbm_throughput.json")
    offload = load_json_optional(data_dir, "offload_results.json")
    sweep = load_json_optional(data_dir, "budget_sweep.json")

    written: list[str] = []

    if figures in ("all", "hbm"):
        if hbm is not None and plot_throughput(
            hbm, ylim=(0, 300), yticks=[0, 100, 200, 300],
            label_offset=5.0, out_dir=out_dir, stem="hbm_throughput",
        ):
            written.append("hbm_throughput")
        elif figures == "hbm":
            raise FileNotFoundError(
                f"Cannot plot hbm_throughput: missing or empty {data_dir / 'hbm_throughput.json'}"
            )

    if figures in ("all", "offload"):
        if offload is not None and plot_throughput(
            offload, ylim=(0, 60), yticks=[0, 20, 40, 60],
            label_offset=1.0, out_dir=out_dir, stem="offload_throughput",
        ):
            written.append("offload_throughput")
        elif figures == "offload":
            raise FileNotFoundError(
                f"Cannot plot offload_throughput: missing or empty {data_dir / 'offload_results.json'}"
            )

    if figures in ("all", "ablations"):
        if plot_ablations(offload, sweep, out_dir):
            written.append("ablations")
        elif figures == "ablations":
            raise FileNotFoundError(
                f"Cannot plot ablations: missing mechanism/sweep JSONs under {data_dir}"
            )

    if figures in ("all", "schematic"):
        plot_residency_pruning_diagram(out_dir)
        written.append("residency_pruning_diagram")

    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate AcceptMoE paper figures from archived or reproduced JSON snapshots."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing aggregated JSON files (default: data/reported).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "figures",
        help="Output directory for PDF and PNG figures.",
    )
    parser.add_argument(
        "--figures",
        choices=("all", "hbm", "offload", "ablations", "schematic"),
        default="all",
        help="Subset of figures to generate (default: all available).",
    )
    args = parser.parse_args()
    written = generate_figures(
        data_dir=args.data_dir,
        out_dir=args.out,
        figures=args.figures,
    )
    print(f"Wrote {', '.join(written)} (PDF + PNG) from {args.data_dir} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
