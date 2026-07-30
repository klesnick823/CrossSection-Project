#!/usr/bin/env python3
"""Combine saved overnight convergence and radical results into summary plots."""

import os
import glob

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONV = os.path.join(PROJECT_ROOT, "validation_data", "convergence")
OUT = os.path.join(PROJECT_ROOT, "validation_data", "overnight")
os.makedirs(OUT, exist_ok=True)

# molecules whose hybrid production model is GOS-BED (BED degenerates); the rest use BED
DEGENERATE = {"CO2", "N2O", "NO"}


def basis_convergence():
    files = sorted(glob.glob(os.path.join(CONV, "ndiffuse_*.csv")))
    if not files:
        print("  no convergence/ndiffuse_*.csv found; skipping basis_convergence")
        return
    fig, ax = plt.subplots(figsize=(8, 5.2))
    cov_i = deg_i = 0
    cov_cols = ["#1f77b4", "#2ca02c", "#17becf", "#9467bd", "#8c564b"]
    deg_cols = ["#d62728", "#ff7f0e", "#e377c2"]
    for f in files:
        name = os.path.basename(f)[len("ndiffuse_") : -len(".csv")]
        d = np.genfromtxt(f, delimiter=",", names=True)
        n, wape = np.atleast_1d(d["n_diffuse"]), np.atleast_1d(d["gosbed_wape"])
        if name in DEGENERATE:
            ax.plot(
                n,
                wape,
                "s--",
                lw=2.6,
                ms=8,
                color=deg_cols[deg_i % len(deg_cols)],
                label=f"{name} (degenerate \u2192 GOS-BED)",
            )
            deg_i += 1
        else:
            ax.plot(
                n,
                wape,
                "o-",
                lw=1.8,
                ms=6,
                color=cov_cols[cov_i % len(cov_cols)],
                label=f"{name} (covered \u2192 BED)",
            )
            cov_i += 1
    ax.set_xlabel("number of diffuse functions  $n_{\\mathrm{diffuse}}$")
    ax.set_ylabel("GOS-BED WAPE vs experiment (%)")
    ax.set_title("Basis convergence of the GOS-BED dipole, per molecule")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    p = os.path.join(OUT, "basis_convergence_summary.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("  wrote", p)


def radicals():
    files = sorted(glob.glob(os.path.join(OUT, "radical_*.npz")))
    if not files:
        print("  no validation_data/overnight/radical_*.npz found; skipping radicals")
        return
    fig, axes = plt.subplots(
        1, len(files), figsize=(6.4 * len(files), 4.8), squeeze=False
    )
    for ax, f in zip(axes[0], files):
        name = os.path.basename(f)[len("radical_") : -len(".npz")]
        z = np.load(f, allow_pickle=True)
        T = z["T"]
        if z["bed"].ndim and z["bed"].size:
            ax.plot(T, z["bed"], "k-", lw=2, label="BED")
        if "gos_bed" in z.files and np.size(z["gos_bed"]):
            ax.plot(T, z["gos_bed"], color="#08519c", ls="--", lw=2, label="GOS-BED")
        ax.plot(
            T,
            z["sigma"],
            color="#cc0000",
            ls=":",
            lw=1.4,
            label=f"selected ({str(z['level'])})",
        )
        ax.set_xscale("log")
        ax.set_ylim(0, None)
        ax.set_xlabel("incident electron energy  T  (eV)")
        ax.set_ylabel(r"$\sigma$  (10$^{-20}$ m$^2$)")
        ipk = float(np.nanmax(z["sigma"]))
        ax.set_title(
            f"{name}:  peak {ipk:.2f} \u00c5$^2$ @ {T[np.argmax(z['sigma'])]:.0f} eV"
            f"  (IP {float(z['ip_eV']):.1f} eV)"
        )
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
        ax.grid(alpha=0.3)
    fig.suptitle(
        "Ab initio ionization cross sections for radicals (no experimental fit)",
        fontsize=12,
    )
    fig.tight_layout()
    p = os.path.join(OUT, "radicals.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("  wrote", p)


if __name__ == "__main__":
    basis_convergence()
    radicals()
