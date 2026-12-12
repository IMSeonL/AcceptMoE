from moe_budget.telemetry import Telemetry


def test_current_dict_records_support_mean_and_summary():
    telemetry = Telemetry()
    telemetry.record(B=7, n_anchor=2, T=16, beta=0.5, natural_B=11)
    telemetry.record(B=9, n_anchor=2, T=16, beta=0.5, natural_B=13)

    assert telemetry.mean_B() == 8.0
    summary = telemetry.summary()
    assert summary["mean_saved_experts_vs_natural"] == 4.0
    assert summary["total_n_anchor"] == 4
    assert summary["mean_n_anchor"] == 2.0
    assert summary["hist_n_anchor"] == {"2": 2}
    assert summary["fraction_calls_with_anchor"] == 1.0


def test_legacy_tuple_records_remain_readable():
    telemetry = Telemetry(calls=[(7, 2, 16, 0.5, 11), (9, 2, 16, 0.5, 13)])

    assert telemetry.mean_B() == 8.0
    summary = telemetry.summary()
    assert summary["mean_B_over_natural_B"] == (
        7 / 11 + 9 / 13
    ) / 2
    assert summary["total_n_anchor"] == 4
    assert summary["min_n_anchor"] == 2
    assert summary["max_n_anchor"] == 2


def test_natural_budget_pairs_do_not_shift_when_some_calls_omit_it():
    telemetry = Telemetry()
    telemetry.record(B=100, n_anchor=2, T=16)
    telemetry.record(B=8, n_anchor=2, T=16, natural_B=12)

    summary = telemetry.summary()
    assert summary["mean_saved_experts_vs_natural"] == 4.0
    assert summary["mean_B_over_natural_B"] == 8 / 12


def test_anchor_off_summary_preserves_explicit_zero_counts():
    telemetry = Telemetry()
    telemetry.record(B=7, n_anchor=0, T=16, natural_B=11)
    telemetry.record(B=9, n_anchor=0, T=16, natural_B=13)

    summary = telemetry.summary()
    assert summary["total_n_anchor"] == 0
    assert summary["mean_n_anchor"] == 0.0
    assert summary["hist_n_anchor"] == {"0": 2}
    assert summary["fraction_calls_with_anchor"] == 0.0


def _reference_summary(calls):
    """Naive full-rebuild summary directly from ``calls`` for bit-for-bit parity."""
    f = Telemetry._field
    bs = [f(c, "B", 0) for c in calls]
    n = len(bs)
    sorted_bs = sorted(bs)

    def percentile(q: float):
        if not n:
            return None
        idx = int(q * n + 0.999999) - 1
        idx = max(0, min(n - 1, idx))
        return sorted_bs[idx]

    hist = {}
    for b in bs:
        hist[str(b)] = hist.get(str(b), 0) + 1
    out = {
        "n_calls": n,
        "mean_B": (sum(bs) / n) if n else None,
        "min_B": min(bs) if n else None,
        "max_B": max(bs) if n else None,
        "p50_B": percentile(0.50),
        "p95_B": percentile(0.95),
        "hist_B": hist,
    }
    anchors = [a for a in (f(c, "n_anchor", 1) for c in calls) if a is not None]
    if anchors:
        ahist = {}
        for a in anchors:
            ahist[str(a)] = ahist.get(str(a), 0) + 1
        out.update({
            "total_n_anchor": sum(anchors),
            "mean_n_anchor": sum(anchors) / len(anchors),
            "min_n_anchor": min(anchors),
            "max_n_anchor": max(anchors),
            "hist_n_anchor": ahist,
            "fraction_calls_with_anchor": sum(a > 0 for a in anchors) / len(anchors),
        })
    betas = [b for b in (f(c, "beta", 3) for c in calls) if b is not None]
    if betas:
        out["beta_first"] = betas[0]
        out["beta_last"] = betas[-1]
        out["beta_mean"] = sum(betas) / len(betas)
    natural_pairs = [
        (f(c, "B", 0), f(c, "natural_B", 4)) for c in calls
        if f(c, "natural_B", 4) is not None
    ]
    if natural_pairs:
        nbs = [nb for _, nb in natural_pairs]
        nhist = {}
        for nb in nbs:
            nhist[str(nb)] = nhist.get(str(nb), 0) + 1
        deltas = [nb - b for b, nb in natural_pairs]
        ratios = [b / nb for b, nb in natural_pairs if nb and nb > 0]
        out.update({
            "mean_natural_B": sum(nbs) / len(nbs),
            "min_natural_B": min(nbs),
            "max_natural_B": max(nbs),
            "hist_natural_B": nhist,
            "mean_saved_experts_vs_natural": sum(deltas) / len(nbs),
            "mean_B_over_natural_B": (sum(ratios) / len(ratios) if ratios else None),
        })
    lids = {lid for lid in (f(c, "layer_id", 5) for c in calls) if lid is not None}
    if lids:
        out["n_layers_observed"] = len(lids)
    return out


def _random_calls(rng, n, natural, legacy=False):
    calls = []
    for _ in range(n):
        b = rng.randint(1, 80)
        anchor = rng.choice([None, 0, 1, 2, 4]) if legacy else rng.choice([0, 1, 2, 4])
        beta = rng.choice([None, 0.25, 0.5, 1.0, rng.random()])
        nb = (b + rng.randint(-3, 40)) if natural and rng.random() < 0.8 else None
        if nb is not None and rng.random() < 0.05:
            nb = 0
        if legacy:
            calls.append((b, anchor, 64, beta, nb))
        else:
            calls.append({"B": b, "n_anchor": anchor, "T": 64, "beta": beta,
                          "natural_B": nb,
                          "layer_id": rng.choice([None, rng.randint(0, 47)])})
    return calls


def test_incremental_summary_matches_full_rebuild_bit_for_bit():
    import json
    import random
    rng = random.Random(20261028)
    for natural in (False, True):
        for legacy in (False, True):
            telemetry = Telemetry()
            history = []
            for chunk in (0, 1, 7, 100, 3, 1000, 250, 4000):
                batch = _random_calls(rng, chunk, natural, legacy)
                if legacy:
                    telemetry.calls.extend(batch)
                else:
                    for c in batch:
                        telemetry.record(B=c["B"], n_anchor=c["n_anchor"], T=c["T"],
                                         beta=c["beta"], natural_B=c["natural_B"],
                                         layer_id=c["layer_id"])
                history.extend(batch)
                got, want = telemetry.summary(), _reference_summary(telemetry.calls)
                # json.dumps compares key order (hist insertion order) and float bits
                assert json.dumps(got) == json.dumps(want), (natural, legacy, len(history))
            telemetry.reset()
            assert telemetry.summary() == _reference_summary([])
            telemetry.record(B=5, n_anchor=1, T=8)
            assert json.dumps(telemetry.summary()) == json.dumps(_reference_summary(telemetry.calls))


def test_summary_cost_does_not_grow_with_history():
    import time
    telemetry = Telemetry()
    for i in range(200_000):
        telemetry.record(B=20 + i % 13, n_anchor=4, T=64, beta=0.5)
    telemetry.summary()
    start = time.perf_counter()
    for i in range(100):           # the sglang sidecar: one summary per 100 calls
        for _ in range(100):
            telemetry.record(B=25, n_anchor=4, T=64, beta=0.5)
        telemetry.summary()
    per_summary = (time.perf_counter() - start) / 100
    assert per_summary < 0.01, per_summary   # full rebuild: ~0.3 s at 200k calls


def test_running_sum_is_bit_identical_to_builtin_sum():
    import math
    import random
    import struct
    from moe_budget.telemetry import _Sum
    rng = random.Random(28)
    pools = [
        lambda: rng.random(),
        lambda: rng.uniform(-1, 1) * 10 ** rng.randint(-12, 12),
        lambda: rng.choice([0.25, 0.5, 1.0, -0.0, 0.0, 1e16, -1e16, 3.0]),
        lambda: rng.choice([1.0, 1e308, 1e308, -1e308]),
        lambda: rng.choice([0.5, math.inf, 2.0]),
        lambda: rng.choice([0.5, 1, True, 2.5]),        # non-floats: builtin fallback
    ]
    bits = lambda v: struct.pack("<d", v) if isinstance(v, float) else repr(v)
    for pool in pools:
        for n in (0, 1, 2, 3, 17, 1000):
            s, items = _Sum(), []
            for _ in range(n):
                x = pool()
                s.add(x)
                items.append(x)
                assert bits(s.value()) == bits(sum(items)), (items[-5:], s.value(), sum(items))
            assert bits(s.value()) == bits(sum(items))


def test_summary_after_every_call_stays_cheap():
    """The native selector dumps the sidecar (summary()) after every call."""
    import time
    telemetry = Telemetry()
    for i in range(400_000):
        telemetry.record(B=20 + i % 13, n_anchor=4, T=64, beta=0.5, natural_B=40)
    telemetry.summary()
    def per_call(k=2000):
        start = time.perf_counter()
        for _ in range(k):
            telemetry.record(B=25, n_anchor=4, T=64, beta=0.5, natural_B=41)
            telemetry.summary()
        return (time.perf_counter() - start) / k
    late = per_call()
    early_t = Telemetry()
    for i in range(1000):
        early_t.record(B=20 + i % 13, n_anchor=4, T=64, beta=0.5, natural_B=40)
    early_t.summary()
    start = time.perf_counter()
    for _ in range(2000):
        early_t.record(B=25, n_anchor=4, T=64, beta=0.5, natural_B=41)
        early_t.summary()
    early = (time.perf_counter() - start) / 2000
    # O(n) list sums: ~2 ms per summary at 400k calls vs ~10 us at 1k
    assert late < 5 * early + 50e-6, (late, early)
