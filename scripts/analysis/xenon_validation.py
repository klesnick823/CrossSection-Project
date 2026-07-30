#!/usr/bin/env python3
"""Compare saved xenon model curves with measured cross sections.

References are the xenon tables compiled by Goebel and Katz from Rapp and Englander-Golden, Stephen and Mark, and Hayashi.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---

import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join("validation_plots", "accuracy")

C_MODEL, C_A, C_B = "#2a78d6", "#1a1a1a", "#a63603"
INK, MUTED, GRIDC = "#1a1a1a", "#666666", "#dddddd"

# ---- measured data, Goebel & Katz Appendix D Table D-1 (cross sections in A^2 = 1e-20 m^2)
RAPP = {
    15: 0.906,
    20: 2.277,
    30: 3.851,
    40: 4.475,
    50: 4.835,
    60: 5.029,
    70: 5.117,
    80: 5.178,
    90: 5.266,
    100: 5.380,
}
STEPHEN = {
    15: 1.15,
    20: 2.42,
    25: 3.81,
    35: 4.17,
    40: 4.30,
    50: 4.29,
    60: 4.37,
    70: 4.54,
    80: 4.59,
    90: 4.48,
    100: 4.31,
}
HAYASHI = {
    9: 0.126,
    10: 0.18,
    12: 0.84,
    15: 2.14,
    16: 2.55,
    18: 3.35,
    20: 3.73,
    25: 3.85,
    30: 3.57,
    40: 2.85,
    50: 2.4,
    60: 2.1,
    70: 1.85,
    80: 1.66,
    90: 1.52,
    100: 1.38,
}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(which="major", color=GRIDC, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def load_model():
    d = np.genfromtxt(
        os.path.join("results", "Xe", "ionization_cross_sections.csv"),
        delimiter=",",
        names=True,
    )
    path = os.path.join("validation_data", "excitation data", "Xe_excitation.csv")
    with open(path) as fh:
        names = next(csv.reader(fh))
    D = np.loadtxt(path, delimiter=",", skiprows=1)
    Te = D[:, names.index("T_eV")]
    if "sigma_total_A2" in names:
        tot = D[:, names.index("sigma_total_A2")]
    else:  # sum every per-channel column (dipole chN_, forbidden xN_, triplet tN_)
        tot = sum(
            D[:, j] for j, n in enumerate(names) if n.startswith(("ch", "x", "t"))
        )
    return d["T_eV"], d["sigma_ionization_A2"], Te, tot


def main():
    os.makedirs(OUT, exist_ok=True)
    Ti, si, Te, se = load_model()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6))

    # ---------------- ionization ----------------
    ax1.plot(Ti, si, "-", color=C_MODEL, lw=2.2, label="model (BED)", zorder=4)
    ax1.plot(
        *zip(*sorted(RAPP.items())),
        "o",
        ms=6,
        mfc="white",
        mec=C_A,
        mew=1.5,
        ls="--",
        color=C_A,
        lw=1.0,
        label="Rapp & Englander-Golden 1965 (total)",
    )
    ax1.plot(
        *zip(*sorted(STEPHEN.items())),
        "s",
        ms=5.5,
        mfc="white",
        mec=C_B,
        mew=1.5,
        ls=":",
        color=C_B,
        lw=1.0,
        label="Stephen & Mark 1984 (partial Xe$^+$)",
    )
    ax1.set_xlim(10, 105)
    ax1.set_ylim(0, 6.6)
    ax1.set_xlabel("electron energy (eV)", color=INK)
    ax1.set_ylabel(r"ionization $\sigma$ ($\rm\AA^2$)", color=INK)
    ax1.set_title(
        "Xe ionization: good above ~30 eV, ~2$\\times$ low near threshold",
        fontsize=10.5,
        color=INK,
    )
    _style(ax1)
    ax1.legend(fontsize=8, framealpha=0.95, loc="lower right")

    # ---------------- excitation ----------------
    ax2.plot(
        Te, se, "-", color=C_MODEL, lw=2.2, label="model (BEf + GOS + Ochkur)", zorder=4
    )
    ax2.plot(
        *zip(*sorted(HAYASHI.items())),
        "o",
        ms=6,
        mfc="white",
        mec=C_A,
        mew=1.5,
        ls="--",
        color=C_A,
        lw=1.0,
        label="Hayashi 1983 (total excitation)",
    )
    ax2.set_xlim(5, 105)
    ax2.set_ylim(0, 4.4)
    ax2.set_xlabel("electron energy (eV)", color=INK)
    ax2.set_ylabel(r"excitation $\sigma$ ($\rm\AA^2$)", color=INK)
    ax2.set_title(
        "Xe excitation: wrong shape — peak too late, tail 2$\\times$ high",
        fontsize=10.5,
        color=INK,
    )
    _style(ax2)
    ax2.legend(fontsize=8, framealpha=0.95, loc="lower right")

    fig.suptitle(
        "Model xenon cross sections vs measured data " "(Goebel & Katz, Appendix D)",
        fontsize=11.5,
        color=INK,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(OUT, "xenon_cross_sections.png"), dpi=170)
    plt.close(fig)
    print(f"wrote {OUT}/xenon_cross_sections.png")


if __name__ == "__main__":
    main()
