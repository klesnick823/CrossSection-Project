#!/usr/bin/env python3
"""Calculate per-state excitation metrics from saved validation data.

Metrics include WAPE, bias, GMFE, uncertainty coverage, regional error, and Maxwellian rate ratios.
"""

import argparse
import csv
import os
import re
import sys

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import excitation_experiment as xdata

DATA_DIR = os.path.join(PROJECT_ROOT, "validation_data", "excitation data")
PLOT_DIR = os.path.join(PROJECT_ROOT, "validation_plots", "excitation data")

from rate_coeffs import maxwell_rate

TE_EV = (2.0, 5.0, 10.0)


def _read_model_csv(label):
    """(T, {colname: sigma}) from <label>_excitation.csv."""
    path = os.path.join(DATA_DIR, f"{label}_excitation.csv")
    with open(path) as fh:
        names = fh.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, 0], {n: data[:, i] for i, n in enumerate(names)}


def _model_channel(cols, W_model):
    """Sum the per-channel columns (chN_..eV_f.. / tN_..eV) whose W matches W_model."""
    out = None
    for name, col in cols.items():
        m = re.match(r"(?:ch|t)\d+_([\d.]+)eV", name)
        if m and abs(float(m.group(1)) - W_model) < 0.06:
            out = col if out is None else out + col
    return out


def _expt_channel(label, state):
    """(E, sigma, unc_fraction) for one evaluated state from excitation_experiment."""
    for c in xdata.EXPERIMENT[label]["channels"]:
        if c["name"] == state:
            return c["E"], c["sigma"], c.get("unc")
    return None, None, None


def assess_state(label, state, W_expt, W_model, T, cols):
    """All metrics for one matched (evaluated state, model channel) pair. None if the
    pairing can't be reconstructed."""
    E, S, unc = _expt_channel(label, state)
    if E is None or W_model is None:
        return None
    mod_curve = _model_channel(cols, W_model)
    if mod_curve is None:
        return None
    m = (S > 0) & (E >= T.min()) & (E <= T.max())
    if m.sum() < 3:
        return None
    Ee, Se = E[m], S[m]
    Me = np.interp(Ee, T, mod_curve)

    wape = 100.0 * np.sum(np.abs(Me - Se)) / np.sum(Se)
    bias = 100.0 * np.sum(Me - Se) / np.sum(Se)
    both = Me > 0  # GMFE only where the model channel is open
    gmfe = (
        float(np.exp(np.mean(np.abs(np.log(Me[both] / Se[both])))))
        if np.any(both)
        else np.nan
    )

    # energy regions relative to the experimental threshold
    x = Ee / W_expt
    regions = {}
    for tag, lo, hi in (("near", 0.0, 2.0), ("peak", 2.0, 6.0), ("tail", 6.0, np.inf)):
        k = (x > lo) & (x <= hi)
        regions[tag] = (
            100.0 * np.sum(np.abs(Me[k] - Se[k])) / np.sum(Se[k])
            if k.sum() >= 2
            else np.nan
        )

    chi2 = cover = np.nan
    if unc:
        z = (Me - Se) / (unc * Se)
        chi2 = float(np.mean(z**2))
        cover = float(np.mean(np.abs(z) <= 1.0))

    ipk_e = int(np.argmax(Se))
    # model peak evaluated on a fine grid inside the experimental range
    fine = np.logspace(np.log10(Ee.min()), np.log10(Ee.max()), 400)
    Mf = np.interp(fine, T, mod_curve)
    peak_ratio = float(Mf.max() / Se.max())
    peak_shift = float(fine[int(np.argmax(Mf))] / Ee[ipk_e])

    # rate-coefficient ratios on a common fine grid over the experimental range,
    # zero below the tabulated threshold for both curves
    Eg = np.logspace(np.log10(max(E.min(), 1e-2)), np.log10(E.max()), 600)
    Sg = np.interp(Eg, E, S, left=0.0)
    Mg = np.where(Eg >= Ee.min() * 0.999, np.interp(Eg, T, mod_curve), 0.0)
    krat = {}
    for Te in TE_EV:
        ke = maxwell_rate(Eg, Sg, [Te])[0]
        km = maxwell_rate(Eg, Mg, [Te])[0]
        krat[Te] = float(km / ke) if ke > 0 else np.nan

    return dict(
        species=label,
        state=state,
        W_expt=W_expt,
        W_model=W_model,
        n=int(m.sum()),
        wape=wape,
        bias=bias,
        gmfe=gmfe,
        wape_near=regions["near"],
        wape_peak=regions["peak"],
        wape_tail=regions["tail"],
        chi2=chi2,
        coverage=cover,
        peak_ratio=peak_ratio,
        peak_shift=peak_shift,
        k2=krat[2.0],
        k5=krat[5.0],
        k10=krat[10.0],
        E=Ee,
        Se=Se,
        Me=Me,
        x=x,
    )


def load_pairs():
    """Matched pairs from excitation_state_matched.csv (written by scripts.validation.excitation)."""
    path = os.path.join(DATA_DIR, "excitation_state_matched.csv")
    out = []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            wm = row["W_model_eV"]
            out.append(
                (
                    row["species"],
                    row["state"],
                    float(row["W_expt_eV"]),
                    None if wm in ("", "None") else float(wm),
                )
            )
    return out


def _fmt(v, spec=".2f", none="    -"):
    return (
        none if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)
    )


def run(selection=None):
    T_cache, results = {}, []
    for label, state, W_expt, W_model in load_pairs():
        if selection and label not in selection:
            continue
        if label not in T_cache:
            T_cache[label] = _read_model_csv(label)
        T, cols = T_cache[label]
        r = assess_state(label, state, W_expt, W_model, T, cols)
        if r is None:
            print(f"{label:>5} {state:<22} -- skipped (unmatched or unreadable)")
            continue
        results.append(r)

    hdr = (
        f"{'species':>5} {'state':<22} {'WAPE':>6} {'bias':>6} {'GMFE':>5} "
        f"{'near':>6} {'peak':>6} {'tail':>6} {'chi2':>5} {'cov':>4} "
        f"{'pk r':>5} {'pk E':>5} {'k(2)':>5} {'k(5)':>5} {'k(10)':>5}"
    )
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for r in results:
        print(
            f"{r['species']:>5} {r['state']:<22} {r['wape']:5.1f}% {r['bias']:+5.1f}% "
            f"{r['gmfe']:5.2f} {_fmt(r['wape_near'], '5.1f')}% {_fmt(r['wape_peak'], '5.1f')}% "
            f"{_fmt(r['wape_tail'], '5.1f')}% {_fmt(r['chi2'], '5.1f')} "
            f"{_fmt(r['coverage'], '4.2f')} {r['peak_ratio']:5.2f} {r['peak_shift']:5.2f} "
            f"{_fmt(r['k2'], '5.2f')} {_fmt(r['k5'], '5.2f')} {_fmt(r['k10'], '5.2f')}"
        )

    dip = [r for r in results if "(triplet)" not in r["state"]]
    tri = [r for r in results if "(triplet)" in r["state"]]
    print("\naggregate (median over states):")
    for tag, grp in (("dipole-allowed", dip), ("triplet", tri)):
        if not grp:
            continue

        def med(k, _g=grp):
            v = [x[k] for x in _g if x[k] is not None and not np.isnan(x[k])]
            return float(np.median(v)) if v else float("nan")

        print(
            f"  {tag:<15} WAPE {med('wape'):5.1f}%  bias {med('bias'):+5.1f}%  "
            f"GMFE {med('gmfe'):.2f}  near/peak/tail "
            f"{med('wape_near'):.0f}/{med('wape_peak'):.0f}/{med('wape_tail'):.0f}%  "
            f"k(5) {med('k5'):.2f}"
        )
    covs = [r["coverage"] for r in results if not np.isnan(r["coverage"])]
    if covs:
        print(
            f"  within stated expt uncertainty: {100*np.mean(covs):.0f}% of points overall"
        )

    _suggest_f(results, T_cache)
    _write_csv(results)
    _parity_plot(results)
    _ratio_plot(results)
    print(
        f"\nwrote accuracy_assessment.csv, assessment_parity.png, assessment_ratio.png"
    )
    return results


def _suggest_f(results, T_cache):
    """Estimate effective oscillator strengths from the evaluated Bethe tail.

    Suggestions are emitted for unanchored or persistently biased channels.
    """
    lines = []
    for r in results:
        if "(triplet)" in r["state"]:
            continue
        k = r["x"] >= 8.0
        if k.sum() < 4:
            continue
        ratio = float(np.median(r["Me"][k] / r["Se"][k]))
        anchored = (r["species"], r["state"]) in xdata.F_EXPT
        if anchored and abs(ratio - 1.0) <= 0.15:
            continue
        f_now = xdata.F_EXPT.get((r["species"], r["state"]))
        # reconstruct the model f for this channel from the state-matched CSV is not
        # available here; suggest a multiplicative correction instead, which the user
        # applies to the current F_EXPT value (anchored) or to the model f (unanchored).
        tag = "refine" if anchored else "new"
        base = (
            f"{f_now:.4f} -> {f_now / ratio:.4f}"
            if f_now
            else f"model f / {ratio:.2f} (take f from the state-matched printout)"
        )
        lines.append(
            f"  [{tag}] {r['species']} {r['state']:<12} tail ratio {ratio:4.2f}"
            f"  suggested f: {base}"
        )
    if lines:
        print(
            "\ntail-fit F_EXPT suggestions (normalise channels to the evaluated Bethe"
            " tails;\nfor NO this is the correct nu'-truncated target):"
        )
        for ln in lines:
            print(ln)


def _write_csv(results):
    keys = [
        "species",
        "state",
        "W_expt",
        "W_model",
        "n",
        "wape",
        "bias",
        "gmfe",
        "wape_near",
        "wape_peak",
        "wape_tail",
        "chi2",
        "coverage",
        "peak_ratio",
        "peak_shift",
        "k2",
        "k5",
        "k10",
    ]
    with open(os.path.join(DATA_DIR, "accuracy_assessment.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in results:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")


def _parity_plot(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    lo, hi = 1e-3, 2.0
    d = np.array([lo, hi])
    ax.fill_between(d, d / 1.25, d * 1.25, color="0.85", lw=0, label=r"$\pm$25%")
    ax.plot(d, d * 2, "k:", lw=0.8)
    ax.plot(d, d / 2, "k:", lw=0.8, label=r"$\times/\div$2")
    ax.plot(d, d, "k-", lw=1.0)
    for r in results:
        mk = "^" if "(triplet)" in r["state"] else "o"
        ax.plot(
            r["Se"],
            r["Me"],
            mk,
            ms=4,
            alpha=0.65,
            mew=0,
            label=(
                f"{r['species']} {r['state'].replace(' (triplet)', '*')}"
                f" ({r['wape']:.0f}%)"
            ),
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"evaluated  $\sigma$  ($\rm\AA^2$)")
    ax.set_ylabel(r"model  $\sigma$  ($\rm\AA^2$)")
    ax.set_title("State-resolved parity: BEf/Ochkur model vs evaluated data")
    ax.legend(fontsize=6.5, ncol=2, framealpha=0.9, loc="upper left")
    ax.grid(which="both", alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "assessment_parity.png"), dpi=150)
    plt.close(fig)


def _ratio_plot(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.axhline(1.0, color="k", lw=1.0)
    ax.axhspan(1 / 1.25, 1.25, color="0.85", lw=0)
    for r in results:
        ls = ":" if "(triplet)" in r["state"] else "-"
        ax.plot(
            r["x"],
            r["Me"] / r["Se"],
            ls,
            marker=".",
            ms=3,
            lw=1.1,
            alpha=0.8,
            label=(
                f"{r['species']} {r['state'].replace(' (triplet)', '*')}"
                f" ({r['wape']:.0f}%)"
            ),
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$E\,/\,W_{\rm threshold}$")
    ax.set_ylabel("model / evaluated")
    ax.set_ylim(0.1, 10)
    ax.set_title("Energy-resolved model/experiment ratio (grey band: $\\pm$25%)")
    ax.legend(fontsize=6.5, ncol=2, framealpha=0.9)
    ax.grid(which="both", alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "assessment_ratio.png"), dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("species", nargs="*")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    if not os.path.exists(os.path.join(DATA_DIR, "excitation_state_matched.csv")):
        sys.exit(
            "run scripts.validation.excitation first (needs its CSVs in validation_data/)"
        )
    run(set(args.species) or None)
