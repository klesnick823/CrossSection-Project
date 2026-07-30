#!/usr/bin/env python3
"""Plot saved HallThruster.jl comparisons for the SPT-100 xenon case.

The figures cover model-chemistry A/B results and the anomalous-transport sweep. Values are transcribed from completed Julia simulations.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join("validation_plots", "thruster")

# palette: categorical hues carry chemistry identity; experiment is neutral ink
C_MODEL, C_BUILTIN = "#2a78d6", "#1baf7a"
C_EXPT = "#4a3aa7"
INK, MUTED, GRIDC, BAND = "#1a1a1a", "#666666", "#dddddd", "#eef1f5"

# ---------------------------------------------------------------- measured run outputs
# reference point (anom scale = 1.0, walls off, 1 ms runs)
AB = {  # (thrust mN, discharge current A, Isp s, anode eff %)
    "model": (105.86, 7.58, 2158, 49.3),
    "builtin": (105.93, 7.14, 2160, 52.8),
}
EXPT = {
    "thrust": (82.0, 83.0),
    "current": (4.5, 4.5),
    "isp": (1600, 1600),
    "eff": (48.0, 51.0),
}

# anomalous-transport sweep, v2 (3 ms runs, efficiency from averaged thrust & power,
# ripple = std/mean of discharge current over the settled window)
SWEEP = {  # scale: {chemistry: (thrust mN, I A, eff %, Isp s, ripple %)}
    1.00: {
        "builtin": (105.58, 7.14, 52.1, 2153, 17.4),
        "model": (107.75, 7.73, 50.1, 2197, 0.6),
    },
    0.60: {
        "builtin": (90.83, 5.69, 48.3, 1852, 104.2),
        "model": (106.50, 6.30, 60.0, 2171, 0.0),
    },
    0.40: {
        "builtin": (89.65, 5.18, 51.7, 1828, 129.2),
        "model": (69.17, 4.96, 32.1, 1410, 296.5),
    },
    0.30: {
        "builtin": (63.51, 3.97, 33.9, 1295, 229.0),
        "model": (98.08, 6.13, 52.3, 2000, 247.4),
    },
    0.22: {
        "builtin": (74.11, 4.30, 42.6, 1511, 180.2),
        "model": (71.37, 4.96, 34.3, 1455, 249.6),
    },
    0.15: {
        "builtin": (62.45, 3.71, 35.1, 1273, 151.0),
        "model": (52.41, 3.42, 26.8, 1068, 197.8),
    },
}
RIPPLE_STABLE = 50.0  # % -- above this the discharge is not a steady operating point


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(which="major", color=GRIDC, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)


# ============================================================ 1. A/B vs experiment
def fig_ab():
    metrics = [
        ("thrust", "thrust (mN)", 0),
        ("current", "discharge current (A)", 1),
        ("isp", "specific impulse (s)", 2),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.0))
    for ax, (key, label, idx) in zip(axes, metrics):
        vals = [AB["builtin"][idx], AB["model"][idx]]
        lo, hi = EXPT[key]
        ax.axhspan(lo, hi, color=BAND, lw=0, zorder=0)
        ax.axhline(
            0.5 * (lo + hi),
            color=C_EXPT,
            lw=1.4,
            ls="--",
            zorder=1,
            label="measured SPT-100",
        )
        bars = ax.bar([0, 1], vals, width=0.56, color=[C_BUILTIN, C_MODEL], zorder=3)
        for b, v in zip(bars, vals):
            ax.annotate(
                f"{v:.4g}",
                xy=(b.get_x() + b.get_width() / 2, v),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=INK,
            )
        # label the experiment line directly, in the clear space right of the bars --
        # a legend box here would sit on top of a bar
        ax.annotate(
            "measured",
            xy=(1.34, 0.5 * (lo + hi)),
            xytext=(0, 5),
            textcoords="offset points",
            fontsize=8.5,
            color=C_EXPT,
            ha="center",
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(
            ["built-in\nrates", "ab initio\nmodel"], fontsize=9, color=INK
        )
        ax.set_ylabel(label, color=INK)
        ax.set_xlim(-0.5, 1.75)
        ax.set_ylim(0, max(max(vals), hi) * 1.22)
        _style(ax)
    fig.suptitle(
        "SPT-100 at 300 V, 5 mg/s Xe: ab initio chemistry vs reference rates "
        "vs experiment",
        fontsize=11,
        color=INK,
        y=0.99,
    )
    fig.text(
        0.5,
        0.005,
        "Both chemistries agree to 0.1% in thrust and share the same ~28% offset "
        "from experiment\n(1-D model: no plume divergence; uncalibrated anomalous "
        "transport) — the offset is not a cross-section error.",
        ha="center",
        fontsize=8.5,
        color=MUTED,
    )
    fig.tight_layout(rect=[0, 0.075, 1, 0.96])
    fig.savefig(os.path.join(OUT, "ab_comparison.png"), dpi=170)
    plt.close(fig)


# ============================================================ 2. anomalous sweep
def fig_sweep():
    scales = sorted(SWEEP)
    fig, (ax, axr) = plt.subplots(
        2,
        1,
        figsize=(7.6, 6.4),
        sharex=True,
        gridspec_kw=dict(height_ratios=[2.0, 1.0]),
    )

    for chem, color, label in (
        ("builtin", C_BUILTIN, "built-in rates"),
        ("model", C_MODEL, "ab initio model"),
    ):
        I = [SWEEP[s][chem][1] for s in scales]
        rip = [SWEEP[s][chem][4] for s in scales]
        ax.plot(scales, I, "-", color=color, lw=1.6, alpha=0.55, zorder=2)
        # filled = steady operating point; open = ripple too large to be steady
        for s, i, r in zip(scales, I, rip):
            steady = r <= RIPPLE_STABLE
            ax.plot(
                s,
                i,
                "o",
                ms=9,
                zorder=4,
                mfc=color if steady else "white",
                mec=color,
                mew=1.8,
            )
        ax.plot([], [], "o", ms=9, mfc=color, mec=color, label=label)
        axr.plot(scales, rip, "-o", color=color, lw=1.6, ms=6, alpha=0.9, zorder=3)

    ax.axhline(4.5, color=C_EXPT, lw=1.4, ls="--", zorder=1, label="measured 4.5 A")
    ax.plot(
        [],
        [],
        "o",
        ms=9,
        mfc="white",
        mec=MUTED,
        mew=1.8,
        label="open = not a steady point",
    )
    ax.set_ylabel("discharge current (A)", color=INK)
    ax.set_ylim(0, 8.6)
    ax.set_title(
        "Anomalous-transport calibration: current never settles at the "
        "measured 4.5 A",
        fontsize=11,
        color=INK,
    )
    _style(ax)
    # lower left: the only region of this panel with no data (current never goes below 3 A)
    ax.legend(fontsize=8.5, framealpha=0.95, loc="lower left")

    axr.axhspan(RIPPLE_STABLE, 320, color=BAND, lw=0, zorder=0)
    axr.axhline(RIPPLE_STABLE, color=MUTED, lw=1.0, ls=":", zorder=1)
    axr.annotate(
        "unstable: ripple exceeds the mean —\ndischarge swings through zero",
        xy=(0.62, 210),
        fontsize=8.5,
        color=MUTED,
    )
    axr.set_ylabel("current ripple\nstd/mean (%)", color=INK)
    axr.set_xlabel(
        r"anomalous transport scale  $s$   "
        r"($\nu_{an} = s\cdot c\,\omega_{ce}$, $s=1$ is HallThruster's default)",
        color=INK,
    )
    axr.set_ylim(0, 320)
    axr.invert_xaxis()  # decreasing mobility to the right = the calibration path
    _style(axr)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "anom_sweep.png"), dpi=170)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    fig_ab()
    fig_sweep()
    print(f"wrote {OUT}/ab_comparison.png and {OUT}/anom_sweep.png")


if __name__ == "__main__":
    main()
