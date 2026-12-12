"""Incremental per-attach telemetry for instrumented diagnostic runs.

In fast mode ``telemetry=None`` skips all recording on the hot path.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

# builtin sum() of exact floats is Neumaier-compensated from CPython 3.12
_COMPENSATED_SUM = sys.version_info >= (3, 12)


class _Sum:
    """``sum(items)`` maintained per append, bit-identical to the builtin.

    The builtin adds the first item to the int start (0 + x), then updates a
    running double and a compensation term for every exact float, and adds
    the compensation at the end when it is non-zero and finite. Any item that
    is not an exact float makes value() fall back to summing the kept list.
    """
    __slots__ = ("items", "f", "c", "exact")

    def __init__(self):
        self.items = []
        self.f = 0
        self.c = 0.0
        self.exact = True

    def add(self, x) -> None:
        self.items.append(x)
        if not self.exact:
            return
        if type(x) is not float:
            self.exact = False
        elif len(self.items) == 1:
            self.f = 0 + x
        elif _COMPENSATED_SUM:
            f = self.f
            t = f + x
            if abs(f) >= abs(x):
                self.c += (f - t) + x
            else:
                self.c += (x - t) + f
            self.f = t
        else:
            self.f += x

    def value(self):
        if not self.exact:
            return sum(self.items)
        if self.c and math.isfinite(self.c):
            return self.f + self.c
        return self.f


@dataclass
class Telemetry:
    """Per-attach accumulator. One instance per BudgetHandle (no globals)."""
    # one entry per budgeted MoE-block call. Older callers pass
    # (B, n_anchor, T, beta); analysis callers may add natural_B, the stock
    # per-block union size before budget masking.
    calls: list = field(default_factory=list)

    def record(self, *, B: int, n_anchor: int, T: int,
               beta: float | None = None,
               natural_B: int | None = None,
               layer_id: int | None = None) -> None:
        self.calls.append({
            "B": int(B),
            "n_anchor": int(n_anchor),
            "T": int(T),
            "beta": beta,
            "natural_B": None if natural_B is None else int(natural_B),
            "layer_id": None if layer_id is None else int(layer_id),
        })

    def reset(self) -> None:
        self.calls.clear()
        self._agg = None

    # ---- aggregation -----------------------------------------------------
    @property
    def n_calls(self) -> int:
        return len(self.calls)

    @staticmethod
    def _field(call, name: str, idx: int):
        """Read both the current dict schema and legacy tuple records."""
        if isinstance(call, dict):
            return call.get(name)
        return call[idx] if len(call) > idx else None

    def mean_B(self) -> float | None:
        """Invocation-weighted mean realized budget across MoE-block calls."""
        if not self.calls:
            return None
        bs = [self._field(c, "B", 0) for c in self.calls]
        return sum(bs) / len(bs)

    def _fold(self) -> dict:
        """Fold calls not yet seen into running aggregates; return them.

        summary() used to rebuild every aggregate from all calls, and the
        sglang sidecar calls it every 100 calls, so a bounded diagnostic run
        cost O(n^2) Python work: decode throughput fell as 1/n (2026-10-28:
        gptoss/humaneval n=100 at ~13 min/doc after 12 docs). ``calls`` is
        append-only (reset() clears it), so the folded prefix is reused. The
        float sums are _Sum, bit-identical to the rebuild's list sums: re-summing
        the lists kept summary() O(n), and the native selector dumps the sidecar
        after every call, so diagnostic decode still fell as ~1/n (2026-10-28:
        59.7% of scheduler time in sum(betas), 96 -> 44 tok/s over 100 docs).
        """
        agg = getattr(self, "_agg", None)
        if agg is None or agg["n"] > len(self.calls):
            agg = self._agg = {
                "n": 0, "bs_sum": 0, "min_B": None, "max_B": None,
                "hist": {}, "anchors_n": 0, "anchors_sum": 0,
                "anchors_pos": 0, "min_n_anchor": None,
                "max_n_anchor": None, "anchor_hist": {}, "betas": _Sum(),
                "natural_n": 0, "natural_sum": 0, "min_natural_B": None,
                "max_natural_B": None, "natural_hist": {},
                "deltas_sum": 0, "ratios": _Sum(), "layer_ids": set(),
            }
        f = self._field
        for c in self.calls[agg["n"]:]:
            b = f(c, "B", 0)
            agg["bs_sum"] += b
            agg["min_B"] = b if agg["min_B"] is None else min(agg["min_B"], b)
            agg["max_B"] = b if agg["max_B"] is None else max(agg["max_B"], b)
            agg["hist"][str(b)] = agg["hist"].get(str(b), 0) + 1
            a = f(c, "n_anchor", 1)
            if a is not None:
                agg["anchors_n"] += 1
                agg["anchors_sum"] += a
                agg["anchors_pos"] += a > 0
                agg["min_n_anchor"] = (a if agg["min_n_anchor"] is None
                                       else min(agg["min_n_anchor"], a))
                agg["max_n_anchor"] = (a if agg["max_n_anchor"] is None
                                       else max(agg["max_n_anchor"], a))
                agg["anchor_hist"][str(a)] = agg["anchor_hist"].get(str(a), 0) + 1
            beta = f(c, "beta", 3)
            if beta is not None:
                agg["betas"].add(beta)
            nb = f(c, "natural_B", 4)
            if nb is not None:
                agg["natural_n"] += 1
                agg["natural_sum"] += nb
                agg["min_natural_B"] = (nb if agg["min_natural_B"] is None
                                        else min(agg["min_natural_B"], nb))
                agg["max_natural_B"] = (nb if agg["max_natural_B"] is None
                                        else max(agg["max_natural_B"], nb))
                agg["natural_hist"][str(nb)] = agg["natural_hist"].get(str(nb), 0) + 1
                agg["deltas_sum"] += nb - b
                if nb and nb > 0:
                    agg["ratios"].add(b / nb)
            lid = f(c, "layer_id", 5)
            if lid is not None:
                agg["layer_ids"].add(lid)
        agg["n"] = len(self.calls)
        return agg

    def summary(self) -> dict:
        agg = self._fold()
        n = agg["n"]

        def percentile(q: float):
            if not n:
                return None
            # Nearest-rank percentile, matching the histogram summaries used by
            # the per-sample probes.
            idx = int(q * n + 0.999999) - 1
            idx = max(0, min(n - 1, idx))
            seen = 0
            for value in sorted(int(k) for k in agg["hist"]):
                seen += agg["hist"][str(value)]
                if seen > idx:
                    return value
            raise AssertionError("histogram does not cover the calls")

        out = {
            "n_calls": n,
            "mean_B": (agg["bs_sum"] / n) if n else None,
            "min_B": agg["min_B"],
            "max_B": agg["max_B"],
            "p50_B": percentile(0.50),
            "p95_B": percentile(0.95),
            "hist_B": dict(agg["hist"]),
        }
        if agg["anchors_n"]:
            out.update({
                "total_n_anchor": agg["anchors_sum"],
                "mean_n_anchor": agg["anchors_sum"] / agg["anchors_n"],
                "min_n_anchor": agg["min_n_anchor"],
                "max_n_anchor": agg["max_n_anchor"],
                "hist_n_anchor": dict(agg["anchor_hist"]),
                "fraction_calls_with_anchor": (
                    agg["anchors_pos"] / agg["anchors_n"]
                ),
            })
        betas = agg["betas"].items
        if betas:  # streaming-beta convergence evidence
            out["beta_first"] = betas[0]
            out["beta_last"] = betas[-1]
            out["beta_mean"] = agg["betas"].value() / len(betas)
        if agg["natural_n"]:
            ratios = agg["ratios"].items
            out.update({
                "mean_natural_B": agg["natural_sum"] / agg["natural_n"],
                "min_natural_B": agg["min_natural_B"],
                "max_natural_B": agg["max_natural_B"],
                "hist_natural_B": dict(agg["natural_hist"]),
                "mean_saved_experts_vs_natural": (
                    agg["deltas_sum"] / agg["natural_n"]),
                "mean_B_over_natural_B": (
                    agg["ratios"].value() / len(ratios) if ratios else None),
            })
        if agg["layer_ids"]:
            out["n_layers_observed"] = len(agg["layer_ids"])
        return out
