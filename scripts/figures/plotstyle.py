#!/usr/bin/env python3
"""Shared publication visual style for AcceptMoE result figures."""
from __future__ import annotations

import matplotlib.pyplot as plt

COLUMN_WIDTH = 3.3125  # inches (AAAI single column)
TEXT_WIDTH = 7.0       # inches (AAAI double column)

COLORS = {
    "ar": "#D3D3D3",
    "sd": "#F1BEB0",
    "ours": "#87CAC4",
    "ours_light": "#C3E2DF",
    "ablated": "#C1ADE3",
    "accent": "#1B7F74",
    "delta": "#C4562F",
    "arrow": "#C00000",
    "text": "#1F2328",
    "muted": "#6B7280",
    "grid": "#E6E9EC",
    "spine": "#9BA3AB",
}

BASE_RC = {
    "font.family": ["TeX Gyre Termes", "DejaVu Serif", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.0,
    "axes.titlesize": 7.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.4,
    "ytick.major.width": 0.4,
    "xtick.major.size": 0.0,
    "ytick.major.size": 1.8,
    "lines.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.transparent": False,
}

BAR_EDGE = {"edgecolor": "black", "linewidth": 0.45}


def use_paper_style() -> None:
    plt.rcParams.update(BASE_RC)


def style_axis(ax, *, ylim=None, yticks=None, show_ylabels=True, boxed=False):
    ax.set_axisbelow(True)
    if boxed:
        ax.grid(True, color=COLORS["grid"], linewidth=0.5, linestyle=(0, (2.2, 2.2)))
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("#3F444A")
            ax.spines[side].set_linewidth(0.65)
    else:
        ax.yaxis.grid(True, color=COLORS["grid"], linewidth=0.5, linestyle="-")
        ax.xaxis.grid(False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(COLORS["spine"])
            ax.spines[side].set_linewidth(0.5)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.tick_params(axis="x", length=0, pad=1.6, colors=COLORS["text"])
    ax.tick_params(axis="y", pad=1.6, colors=COLORS["text"])
    if not show_ylabels:
        ax.tick_params(axis="y", labelleft=False, left=False)
        ax.spines["left"].set_visible(False)


def panel_title(ax, text: str) -> None:
    ax.set_title(text, loc="left", pad=2.0, color=COLORS["text"])


def bar_group(ax, x, values, width, color, label=None, **kwargs):
    options = dict(BAR_EDGE)
    options.update(kwargs)
    return ax.bar(x, values, width, color=color, label=label, zorder=3, **options)


def figure_legend(fig, handles, labels, *, ncol, y=1.0, x=0.545, **kwargs):
    options = {
        "frameon": False,
        "columnspacing": 1.1,
        "handlelength": 1.1,
        "handleheight": 0.9,
        "handletextpad": 0.4,
        "borderpad": 0.0,
        "borderaxespad": 0.0,
    }
    options.update(kwargs)
    return fig.legend(
        handles, labels, ncol=ncol, loc="upper center", bbox_to_anchor=(x, y), **options
    )
