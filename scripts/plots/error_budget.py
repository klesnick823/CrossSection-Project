#!/usr/bin/env python3
"""Rank matched excitation channels by their share of validation error.

Reports channel WAPE, bias, error region, rate ratio, and a suggested fix class using saved validation outputs only.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---

import os
import sys

import numpy as np

from scripts.validation import accuracy as aa


def collect(selection=None):
    """Per-matched-state metric dicts (accuracy.assess_state), with E/Se/Me arrays."""
    matched = os.path.join(aa.DATA_DIR, "excitation_state_matched.csv")
    if not os.path.exists(matched):
        sys.exit(
            "run scripts.validation.excitation first (needs its CSVs in validation_data/)."
        )
    results, cache = [], {}
    for label, state, W_expt, W_model in aa.load_pairs():
        if selection and label not in selection:
            continue
        try:
            if label not in cache:
                cache[label] = aa._read_model_csv(label)
            T, cols = cache[label]
            r = aa.assess_state(label, state, W_expt, W_model, T, cols)
        except Exception:
            r = None
        if r is not None:
            results.append(r)
    return results


def _fix_class(r):
    if "(triplet)" in r["state"]:
        return "triplet"
    # region carrying the most error
    regions = {
        k: r[f"wape_{k}"]
        for k in ("near", "peak", "tail")
        if r.get(f"wape_{k}") is not None and not np.isnan(r[f"wape_{k}"])
    }
    worst = max(regions, key=regions.get) if regions else None
    bias = r.get("bias")
    if bias is not None and abs(bias) >= 40.0:
        return "anchorable"  # large single-signed offset -> rescale f
    if worst == "near":
        return "near-threshold"
    return "shape"


def budget(results):
    for r in results:
        E, Se, Me = r["E"], r["Se"], r["Me"]
        r["abs_err"] = float(
            np.sum(np.abs(Me - Se))
        )  # same weighting as WAPE numerator
        r["expt_sum"] = float(np.sum(Se))
        r["fix"] = _fix_class(r)
    tot = sum(r["abs_err"] for r in results) or 1.0
    for r in results:
        r["contrib"] = 100.0 * r["abs_err"] / tot
    return sorted(results, key=lambda r: -r["contrib"])


def _region(r):
    regions = {k: r.get(f"wape_{k}") for k in ("near", "peak", "tail")}
    regions = {k: v for k, v in regions.items() if v is not None and not np.isnan(v)}
    return max(regions, key=regions.get) if regions else "-"


def report(results):
    ranked = budget(results)
    hdr = (
        f"{'#':>2}  {'species':>5} {'state':<22} {'share':>6} {'WAPE':>6} {'bias':>7} "
        f"{'region':>6} {'k(5)':>5}  fix-class"
    )
    print(
        "\nRANKED ERROR BUDGET  (share of total |model - evaluated| deviation)\n"
        + hdr
        + "\n"
        + "-" * len(hdr)
    )
    for i, r in enumerate(ranked, 1):
        k5 = r.get("k5")
        print(
            f"{i:>2}  {r['species']:>5} {r['state']:<22} {r['contrib']:5.1f}% "
            f"{r['wape']:5.0f}% {r['bias']:+6.0f}% {_region(r):>6} "
            f"{('-' if k5 is None or np.isnan(k5) else f'{k5:4.2f}'):>5}  {r['fix']}"
        )

    # class totals + cumulative
    by_class = {}
    for r in ranked:
        by_class[r["fix"]] = by_class.get(r["fix"], 0.0) + r["contrib"]
    print(
        "\nerror by fix-class:  "
        + "   ".join(
            f"{k} {v:.0f}%" for k, v in sorted(by_class.items(), key=lambda kv: -kv[1])
        )
    )
    cum = np.cumsum([r["contrib"] for r in ranked])
    n80 = int(np.searchsorted(cum, 80.0)) + 1
    top = ", ".join(
        f"{r['species']} {r['state'].replace(' (triplet)','*')}" for r in ranked[:n80]
    )
    print(f"top {n80} channels carry 80% of the error: {top}")
    _plot(ranked)
    return ranked


def _plot(ranked, path="data/error_budget.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{r['species']} {r['state'].replace(' (triplet)','*')}" for r in ranked]
    vals = [r["contrib"] for r in ranked]
    cols = ["#d62728" if "(triplet)" in r["state"] else "#3b6fb6" for r in ranked]
    fig, ax = plt.subplots(figsize=(8.6, max(3.5, 0.34 * len(ranked) + 1)))
    ax.barh(range(len(ranked))[::-1], vals, color=cols, alpha=0.85)
    ax.set_yticks(range(len(ranked))[::-1])
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("share of total model-vs-evaluated error (%)")
    ax.set_title("Excitation error budget (blue = dipole, red = triplet)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    res = collect(set(sys.argv[1:]) or None)
    if not res:
        sys.exit("no matched channels found.")
    report(res)
