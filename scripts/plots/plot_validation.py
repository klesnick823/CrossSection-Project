#!/usr/bin/env python3
"""Plot saved ionization validation data without rerunning PySCF.

Default figures show BED, BEB, GOS-BED, experiment, and faint orbital curves. ``--full`` also shows direct GOS-Born and Ochkur intermediates.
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
import glob

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "validation_data")
OUT_DIR = os.path.join(HERE, "validation_plots")


def _load(key):
    path = os.path.join(DATA_DIR, f"{key}.npz")
    return np.load(path, allow_pickle=True) if os.path.exists(path) else None


def _all_keys():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.npz")))
    keys = [os.path.splitext(os.path.basename(f))[0] for f in files]
    # order by the stored 'order' field (the MOLECULES order), not alphabetically
    return sorted(keys, key=lambda k: int(_load(k)["order"]))


def _pct(x):
    return f"{x:.1f}%" if np.isfinite(x) else "--"


def plot_one(ax, z, full=False):
    """Draw one species panel from its loaded .npz. full=True also overlays the GOS
    pedagogical intermediates (direct PWBA, Ochkur)."""
    key = str(z["key"])
    T = z["T"]

    for row in z["orb_beb"]:  # faint per-orbital BEB
        ax.plot(T, row, color="0.78", lw=0.8, zorder=0)
    ax.plot(T, z["sig_bed"], "k-", lw=2.4, label="BED total (this work)")
    ax.plot(T, z["sig_beb"], "r--", lw=1.8, label="BEB total (this work)")

    note = [
        f"BED WAPE {_pct(float(z['wape_bed']))}",
        f"BEB WAPE {_pct(float(z['wape_beb']))}",
    ]

    if (
        "sig_bed_gross" in z.files and z["sig_bed_gross"].size
    ):  # charge-weighted (gross)
        ax.plot(
            T,
            z["sig_bed_gross"],
            color="#6a51a3",
            ls=(0, (4, 1, 1, 1)),
            lw=2.2,
            label="BED gross (charge-weighted)",
        )
        note.append(f"BED gross WAPE {_pct(float(z['wape_bed_gross']))}")
    if bool(z["has_gos"]):
        if full:  # pedagogical intermediates, only on request
            ax.plot(
                T,
                z["sig_gos_direct"],
                color="#c6dbef",
                ls=":",
                lw=1.4,
                label="direct GOS-Born (PWBA)",
            )
            ax.plot(
                T,
                z["sig_gos_ochkur"],
                color="#6baed6",
                ls="-.",
                lw=1.6,
                label="GOS-Born + exchange (Ochkur)",
            )
        ax.plot(
            T,
            z["sig_gosbed"],
            color="#08519c",
            ls=(0, (5, 1)),
            lw=2.4,
            label="GOS-BED (dipole + Mott)",
        )
        if full:
            note.append(f"GOS WAPE {_pct(float(z['wape_gos']))}")
            note.append(f"GOS+x WAPE {_pct(float(z['wape_gosx']))}")
        note.append(f"GOS-BED WAPE {_pct(float(z['wape_gosbed']))}")

    if bool(z["has_expt"]):
        E, S, frac = z["expt_E"], z["expt_S"], float(z["expt_err"])
        lbl = f"experiment ({str(z['expt_ref'])}"
        lbl += f", $\\pm${frac*100:.0f}%)" if frac else ")"
        ax.errorbar(
            E,
            S,
            yerr=frac * S,
            fmt="s",
            color="#222222",
            ms=6,
            mfc="none",
            mew=1.2,
            ls="none",
            elinewidth=1.0,
            capsize=2.5,
            ecolor="#888888",
            zorder=3,
            label=lbl,
        )
        if bool(z["gross"]):
            note.append("(expt is gross)")
        if "hybrid_method" in z.files:  # the auto-selected production model
            hm = str(z["hybrid_method"])
            note.append(
                f"--> HYBRID: {hm} ({_pct(float(z['wape_hybrid']))}, "
                f"cov {float(z['cover_frac']):.2f})"
            )
        ax.text(
            0.97,
            0.06,
            "\n".join(note),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9),
        )

    ax.set_xscale("log")
    ax.set_xlim(T.min(), T.max())
    ax.set_ylim(0, None)  # auto-scale to the production curves now the overshooting
    ax.set_xlabel("incident electron energy  T  (eV)")  # GOS intermediates are gone
    ax.set_ylabel(r"cross section  $\sigma$  (10$^{-20}$ m$^2$ = $\rm\AA^2$)")
    title = f"Total electron-impact ionization cross section: {key}"
    if not bool(z["has_expt"]):
        title += "  (no experimental data)"
    ax.set_title(title)
    # upper-left is clear on every panel (all curves -> 0 at low energy); a light frame keeps
    # it readable over the faint per-orbital lines. "best" auto-placement drifted mid-plot.
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9, borderaxespad=0.6)
    ax.grid(alpha=0.25)


def main():
    args = sys.argv[1:]
    full = "--full" in args
    wanted = [a for a in args if not a.startswith("-")]
    os.makedirs(OUT_DIR, exist_ok=True)

    keys = wanted or _all_keys()
    if not keys:
        sys.exit(
            f"no data files in {DATA_DIR} -- run:  python -m scripts.validation.ionization --gos"
        )

    drawn = []
    for key in keys:
        z = _load(key)
        if z is None:
            print(f"  {key}: no data file, skipped")
            continue
        fig, ax = plt.subplots(figsize=(7.6, 5.2))
        plot_one(ax, z, full=full)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"{key}_vs_expt.png"), dpi=140)
        plt.close(fig)
        drawn.append(key)
        print(f"  {key}_vs_expt.png")

    if drawn:  # montage
        n = len(drawn)
        ncol = 2
        nrow = (n + ncol - 1) // ncol
        figM, axes = plt.subplots(nrow, ncol, figsize=(7.6 * ncol, 5.2 * nrow))
        axes = np.atleast_1d(axes).ravel()
        for ax, key in zip(axes, drawn):
            plot_one(ax, _load(key), full=full)
        for ax in axes[len(drawn) :]:
            ax.axis("off")
        figM.tight_layout()
        figM.savefig(os.path.join(OUT_DIR, "ALL_vs_expt.png"), dpi=120)
        plt.close(figM)
        print("  ALL_vs_expt.png")

    print(
        f"\nfigures -> {OUT_DIR}"
        + ("   (--full: GOS intermediates overlaid)" if full else "")
    )


if __name__ == "__main__":
    main()
