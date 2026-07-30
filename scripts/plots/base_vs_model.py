#!/usr/bin/env python3
"""Compare model excitation channels with an LXCat base set.

The plot shows individual and summed electronic-excitation curves; vibrational channels are retained only as context.
"""

import argparse
import os
import re
import sys

import numpy as np

from scripts.plots import lxcat as pl

MAXLBL = 6  # max individually-coloured/labelled channels per side (base, model)


def _ch_W(name):
    """Threshold (eV) parsed from a model channel column name (ch1_8.02eV_f.. / t1_6.01eV)."""
    m = re.search(r"_([\d.]+)eV", name)
    return float(m.group(1)) if m else 0.0


def _merge(chs, tol=0.15):
    """Merge channels (W, E, sigma) with the same threshold (within tol eV) by summing sigma
    -- collapses degenerate components (Pi doublets, atomic manifolds) into one labelled curve.
    Same-grid channels (model, common T) sum directly; base channels are interp'd onto the
    first member's grid."""
    out = []
    for W, E, s in sorted(chs, key=lambda c: c[0]):
        if out and abs(W - out[-1][0]) < tol:
            E0, s0 = out[-1][1], out[-1][2]
            add = (
                s
                if (len(E0) == len(E) and np.allclose(E0, E))
                else np.interp(E0, E, s, left=0, right=0)
            )
            out[-1] = (out[-1][0], E0, s0 + add)
        else:
            out.append((W, E, s))
    return out


def read_model_csv(path):
    """(T_eV, {name: sigma_A2}) from an excitation.save_csv file. Returns the total curve and
    the per-channel curves (dipole ch*, forbidden x*, triplet t*)."""
    with open(path) as fh:
        names = fh.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    cols = {n: data[:, i] for i, n in enumerate(names)}
    T = data[:, 0]
    total = cols.get("sigma_total_A2", cols.get("sigma_dipole_A2"))
    # per-channel columns are named like ch1_8.02eV_f0.176 / x1_9.5eV / t1_6.01eV
    channels = {
        n: v for n, v in cols.items() if n.startswith(("ch", "x", "t")) and "eV" in n
    }
    return T, total, channels


def _is_dissociative(name):
    """True if an LXCat excitation product indicates dissociation (fragments), which a
    bound-state model does not produce. Detects '+' or >=2 fragment tokens, e.g.
    'CO2 -> CO(X) + O(1D)' or 'CH4 -> CH3 H'. Bound states ('CO -> CO*(A1Pi)',
    'CO2 -> CO2(e1)') return False."""
    prod = name.split("->")[-1].strip()
    if "+" in prod:
        return True
    toks = [t for t in prod.split() if t and (t[0].isupper() or t[0].isdigit())]
    return len(toks) >= 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="LXCat base set (txt)")
    ap.add_argument(
        "--model", required=True, help="model excitation CSV (excitation.save_csv)"
    )
    ap.add_argument("--out", help="output PNG (default: <model>_vs_base.png)")
    ap.add_argument("--title", help="plot title")
    ap.add_argument(
        "--no-channels",
        action="store_true",
        help="draw only the sums, not the individual channels",
    )
    ap.add_argument(
        "--include-dissociative",
        action="store_true",
        help="include base dissociative-excitation channels in the base sum "
        "(default: shown separately, excluded from the bound-vs-bound sum)",
    )
    args = ap.parse_args(argv)

    blocks = pl.parse_lxcat(open(args.base).read())
    elec = [b for b in blocks if b["category"] == "electronic"]
    dissoc = [b for b in elec if _is_dissociative(b["name"])]
    bound = (
        elec
        if args.include_dissociative
        else [b for b in elec if not _is_dissociative(b["name"])]
    )
    vib = [b for b in blocks if b["category"] == "vibrational"]
    print(
        f"base electronic: {len(elec)} channels ({len(elec) - len(dissoc)} bound, "
        f"{len(dissoc)} dissociative)"
        + (
            ""
            if args.include_dissociative
            else " -- dissociative excluded from the bound sum"
        )
    )
    if not bound:
        print(
            f"  note: no BOUND electronic channels in {os.path.basename(args.base)} -- its "
            "excitation is dissociative, which the bound-state model does not produce."
        )
    T, model_tot, model_ch = read_model_csv(args.model)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 5.8))

    # base: faint vibrational context
    for i, b in enumerate(vib):
        ax.plot(
            b["E"],
            b["sigma"] * 1e20,
            "-",
            color="0.85",
            lw=0.8,
            alpha=0.6,
            label="base vibrational" if i == 0 else None,
        )
    # base: dissociative channels (context only; not comparable to a bound-state model)
    if not args.include_dissociative:
        for i, b in enumerate(dissoc):
            ax.plot(
                b["E"],
                b["sigma"] * 1e20,
                ":",
                color="0.55",
                lw=1.0,
                alpha=0.7,
                label="base dissociative (not modeled)" if i == 0 else None,
            )
    # --- per-channel comparison: colour each channel by its THRESHOLD, so a base channel
    #     (solid) and a model channel (dashed) at the same energy share a colour -- pair them
    #     by colour. Only the strongest MAXLBL per side are coloured/labelled; the rest are
    #     thin grey. The two SUMS are bold black (base) and crimson (model), zorder on top.
    import matplotlib.cm as cm

    base_ch = _merge(
        [(float(b["threshold"] or 0.0), b["E"], b["sigma"] * 1e20) for b in bound]
    )
    modl_ch = _merge([(_ch_W(n), T, v) for n, v in model_ch.items()])

    def _strong(chs):
        return set(sorted(range(len(chs)), key=lambda i: -chs[i][2].max())[:MAXLBL])

    sb, sm = _strong(base_ch), _strong(modl_ch)
    Ws = [
        w for w in ([base_ch[i][0] for i in sb] + [modl_ch[i][0] for i in sm]) if w > 0
    ]
    wlo, whi = (min(Ws), max(Ws)) if Ws else (5.0, 20.0)

    def _col(W):
        return cm.viridis((W - wlo) / max(whi - wlo, 1e-6)) if W > 0 else "0.6"

    if not args.no_channels:
        for i, (W, E, s) in enumerate(base_ch):
            if i in sb:
                ax.plot(
                    E,
                    s,
                    "-",
                    color=_col(W),
                    lw=1.6,
                    alpha=0.95,
                    label=f"base {W:.1f} eV",
                )
            else:
                ax.plot(E, s, "-", color="0.78", lw=0.7, alpha=0.5)
        for i, (W, E, s) in enumerate(modl_ch):
            if i in sm:
                ax.plot(
                    E,
                    s,
                    "--",
                    color=_col(W),
                    lw=1.6,
                    alpha=0.95,
                    label=f"model {W:.1f} eV",
                )
            else:
                ax.plot(E, s, "--", color="0.78", lw=0.7, alpha=0.5)

    if bound:
        grid = np.logspace(
            np.log10(min(b["E"][b["E"] > 0].min() for b in bound)),
            np.log10(max(b["E"].max() for b in bound)),
            400,
        )
        base_sum = (
            np.sum(
                [np.interp(grid, b["E"], b["sigma"], left=0, right=0) for b in bound],
                axis=0,
            )
            * 1e20
        )
        lbl = (
            "base electronic (SUM)"
            if args.include_dissociative
            else "base bound electronic (SUM)"
        )
        ax.plot(grid, base_sum, "-", color="k", lw=2.8, label=lbl, zorder=7)
    if model_tot is not None:
        ax.plot(
            T,
            model_tot,
            "--",
            color="crimson",
            lw=2.8,
            label="model excitation (SUM)",
            zorder=8,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("electron energy  (eV)")
    ax.set_ylabel(r"cross section  ($\rm\AA^2$)")
    ax.set_title(
        args.title or f"{os.path.basename(args.base)}  base vs model excitation"
    )
    ax.grid(which="both", alpha=0.25)
    ax.set_ylim(1e-3, None)
    ax.legend(
        fontsize=7.5,
        framealpha=0.9,
        ncol=1,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )
    fig.tight_layout()
    out = args.out or (os.path.splitext(args.model)[0] + "_vs_base.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"base electronic channels: {len(elec)}   model channels: {len(model_ch)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
