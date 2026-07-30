#!/usr/bin/env python3
"""Compare a complete LXCat set with one using model excitation channels.

A two-term Boltzmann solve reports transport and Townsend changes. Elastic, vibrational, ionization, attachment, and dissociation channels remain from the base set.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---

import argparse
import sys
import re
import warnings

import numpy as np
import scipy.integrate as _si

if not hasattr(_si, "simps"):  # scipy >= 1.14 removed the simps alias
    _si.simps = _si.simpson
from bolos import parser as bparser, solver as bsolver_mod, grid as bgrid

# bolos numerics emit benign RuntimeWarnings at grid edges (1/sqrt(eps) at eps->0 etc.)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ------------------------------------------------------------------ LXCat text surgery
BLOCK_KEYS = (
    "MOMENTUM",
    "ELASTIC",
    "EFFECTIVE",
    "EXCITATION",
    "IONIZATION",
    "ATTACHMENT",
    "ROTATIONAL",
)


def split_blocks(text):
    """Split LXCat text into (kind, lines) blocks; comments outside blocks are dropped.
    A block runs from its keyword line through the SECOND dashed separator."""
    lines = text.splitlines()
    blocks, i = [], 0
    while i < len(lines):
        if lines[i].strip() in BLOCK_KEYS:
            j, dashes = i + 1, 0
            while j < len(lines) and dashes < 2:
                if set(lines[j].strip()) == {"-"} and len(lines[j].strip()) > 4:
                    dashes += 1
                j += 1
            blocks.append((lines[i].strip(), lines[i:j]))
            i = j
        else:
            i += 1
    return blocks


def _block_threshold(blk):
    """Threshold energy (eV) of an EXCITATION/IONIZATION block: the first line after
    the keyword that parses as a single bare float."""
    for ln in blk[1:6]:
        parts = ln.strip().split()
        # 1 token: normal threshold line; 2 tokens: reversible (<->) block whose line is
        # "<energy> <g1/g0 ratio>" (e.g. CO2 v=010: "0.083  2.0"). Take the first as threshold.
        if len(parts) in (1, 2):
            try:
                return float(parts[0])
            except ValueError:
                continue
    return None


def _is_dissociative(blk):
    """Return whether an LXCat reaction splits the heavy target into fragments."""
    for ln in blk[1:6]:
        if "->" in ln:
            prod = ln.split("->", 1)[1]
            prod = re.sub(r"^\s*E\s*\+", "", prod, count=1)  # drop scattered electron
            prod = prod.split(",")[0]  # drop trailing ', Excitation'
            return "+" in prod
    return False


def build_variant(base_text, model_text=None, effective_as_elastic=True, vib_cut=3.0):
    """Replace bound electronic excitation while preserving other base channels."""
    out = []
    n_dropped, n_vib, n_diss = 0, 0, 0
    for kind, blk in split_blocks(base_text):
        if kind == "ROTATIONAL":
            continue  # bolos has no ROTATIONAL reader
        if model_text is not None and kind == "EXCITATION":
            thr = _block_threshold(blk)
            is_elec = (thr is None) or (thr >= vib_cut)
            if is_elec and not _is_dissociative(blk):
                n_dropped += 1  # bound electronic: swap out
                continue
            if is_elec:
                n_diss += 1  # dissociative electronic: keep
            else:
                n_vib += 1  # vibrational: keep
        if kind == "EFFECTIVE" and effective_as_elastic:
            blk = ["ELASTIC"] + blk[1:]
        out.append("\n".join(blk))
    if model_text is not None:
        mblocks = [
            "\n".join(b) for k, b in split_blocks(model_text) if k == "EXCITATION"
        ]
        if not mblocks:
            sys.exit("model file contains no EXCITATION blocks")
        out += mblocks
        print(
            f"  swapped {n_dropped} base BOUND-electronic excitation blocks for "
            f"{len(mblocks)} model blocks (kept {n_vib} vibrational + {n_diss} dissociative)"
        )
    return "\n\n".join(out) + "\n"


# ------------------------------------------------------------------ Boltzmann driver
def solve_set(text, gas, en_grid, emax=80.0, ncells=300, kT_K=300.0):
    """Two-term solve over the E/N grid (Td). Returns dict of arrays: w (m/s),
    mean_energy (eV), alphaN (m^2, reduced Townsend). Continuation in E/N."""
    import io as _io

    processes = bparser.parse(_io.StringIO(text))
    g = bgrid.QuadraticGrid(1e-4, emax, ncells)  # tiny floor avoids 1/sqrt(0)
    bs = bsolver_mod.BoltzmannSolver(g)
    bs.load_collisions(processes)
    if gas not in bs.target or not bs.target[gas].elastic:
        sys.exit(
            f"target {gas!r} has no ELASTIC/EFFECTIVE block in the set "
            f"(targets: {[k for k, t in bs.target.items() if t.elastic]})"
        )
    bs.target[gas].density = 1.0
    bs.kT = kT_K * bsolver_mod.KB / bsolver_mod.ELECTRONVOLT
    ion_procs = [p for _t, p in bs.iter_growth() if p.kind.upper() == "IONIZATION"]
    w = np.full(len(en_grid), np.nan)
    me = np.full(len(en_grid), np.nan)
    aN = np.full(len(en_grid), np.nan)
    dmu = np.full(len(en_grid), np.nan)
    f = None
    for i, en in enumerate(en_grid):
        bs.EN = en * bsolver_mod.TOWNSEND
        bs.init()
        f0 = bs.maxwell(2.0) if f is None else f
        try:
            f = bs.converge(f0, maxn=400, rtol=1e-6)
        except Exception as e:
            print(f"  E/N={en:.3g} Td: no convergence ({type(e).__name__}), skipped")
            f = None
            continue
        mun = bs.mobility(f)  # mu*N (1/(m V s))
        w[i] = mun * bs.EN
        me[i] = bs.mean_energy(f)
        dmu[i] = bs.diffusion(f) / mun  # D/mu, characteristic
        k_ion = sum(bs.rate(f, p) for p in ion_procs)  # energy (V = eV) ^
        aN[i] = k_ion / w[i] if w[i] > 0 else np.nan  # alpha/N, m^2
    return dict(w=w, mean_energy=me, alphaN=aN, dmu=dmu)


def read_swarm_csv(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    return d[d.dtype.names[0]], d[d.dtype.names[1]]


def wape(en_grid, y, exp):
    """WAPE (%) of y(en_grid) against experimental (EN, value) within the overlap
    range; None when there is no overlap or no experiment."""
    if exp is None:
        return None
    m = (en_grid >= exp[0].min()) & (en_grid <= exp[0].max()) & np.isfinite(y)
    if not m.any():
        return None
    ye = np.interp(en_grid[m], exp[0], exp[1])
    return 100.0 * np.sum(np.abs(y[m] - ye)) / np.sum(ye)


# ------------------------------------------------------------------ self test
REID = """ELASTIC
Reid
 1.360000e-4
COMMENT: Reid ramp model gas, constant elastic 6e-20 m2.
COLUMNS: Energy (eV) | Cross section (m2)
-----------------------------
 0.0\t6.0e-20
 100.\t6.0e-20
-----------------------------

EXCITATION
Reid -> Reid*
 2.000000e-1
COMMENT: ramp 10*(eps-0.2) e-20 m2.
COLUMNS: Energy (eV) | Cross section (m2)
-----------------------------
 0.2\t0.0
 100.\t9.98e-18
-----------------------------

IONIZATION
Reid -> Reid^+
 1.590000e+1
COMMENT: token, so growth terms exist.
COLUMNS: Energy (eV) | Cross section (m2)
-----------------------------
 15.9\t0.0
 100.\t1.0e-22
-----------------------------
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", help="complete LXCat base set (txt)")
    ap.add_argument("--model", help="model excitation file from lxcat_export.py")
    ap.add_argument("--gas", help="target species name as used in the base set")
    ap.add_argument("--swarm", help="experimental swarm CSV: EN_Td, w_ms")
    ap.add_argument(
        "--dmu", help="experimental characteristic-energy CSV: EN_Td, D/mu eV"
    )
    ap.add_argument(
        "--townsend",
        help="experimental reduced-Townsend CSV: EN_Td, alphaN_m2 "
        "(LXCat lists alpha/N in m2; some tables use cm2 -- convert)",
    )
    ap.add_argument("--en", default="2:600:16", help="E/N grid Td as min:max:n (log)")
    ap.add_argument(
        "--vib-cut",
        type=float,
        default=3.0,
        help="EXCITATION blocks below this threshold (eV) are treated as "
        "vibrational and kept during the swap (default 3.0)",
    )
    ap.add_argument("--emax", type=float, default=80.0, help="energy grid top (eV)")
    ap.add_argument("--out", default="swarm_check", help="output prefix")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        en = np.array([6.0, 12.0, 24.0])
        r = solve_set(REID, "Reid", en, emax=6.0, ncells=200)
        ok = np.all(np.isfinite(r["w"])) and np.all(np.diff(r["w"]) > 0)
        for e, w, m in zip(en, r["w"], r["mean_energy"]):
            print(f"  E/N={e:5.1f} Td  w={w:.4e} m/s  <eps>={m:.4f} eV")
        print("selftest:", "ok (converged, w monotonic)" if ok else "FAILED")
        sys.exit(0 if ok else 1)

    if not (args.base and args.gas):
        ap.error("--base and --gas required (or --selftest)")
    lo, hi, n = args.en.split(":")
    en_grid = np.logspace(np.log10(float(lo)), np.log10(float(hi)), int(n))
    base_text = open(args.base).read()

    print("solving BASE set...")
    base = solve_set(build_variant(base_text), args.gas, en_grid, emax=args.emax)
    results = [("base set", base)]
    if args.model:
        print("solving base set with MODEL excitation swapped in...")
        var_text = build_variant(
            base_text, open(args.model).read(), vib_cut=args.vib_cut
        )
        open(args.out + "_swapped_set.txt", "w").write(var_text)
        results.append(
            ("model excitation", solve_set(var_text, args.gas, en_grid, emax=args.emax))
        )
    exp = read_swarm_csv(args.swarm) if args.swarm else None
    exp_dmu = read_swarm_csv(args.dmu) if args.dmu else None
    exp_aN = read_swarm_csv(args.townsend) if args.townsend else None

    # ---- table + csv
    cols, names = [en_grid], ["EN_Td"]
    for tag, r in results:
        t = tag.replace(" ", "_")
        cols += [r["w"], r["mean_energy"], r["dmu"], r["alphaN"]]
        names += [f"w_{t}_ms", f"meaneV_{t}", f"Dmu_{t}_eV", f"alphaN_{t}_m2"]
    np.savetxt(
        args.out + ".csv",
        np.column_stack(cols),
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    print(
        f"\n{'E/N(Td)':>9}"
        + "".join(f" {t:>18}" for t, _ in results)
        + ("  |  expt w" if exp is not None else "")
    )
    for i, en in enumerate(en_grid):
        row = f"{en:9.3g}" + "".join(f" {r['w'][i]:12.4e} m/s " for _, r in results)
        if exp is not None and exp[0].min() <= en <= exp[0].max():
            row += f" | {np.interp(en, exp[0], exp[1]):.4e}"
        print(row)
    for tag, r in results:
        v = wape(en_grid, r["w"], exp)
        if v is not None:
            print(f"  drift-velocity WAPE vs experiment [{tag}]: {v:.1f}%")
        v = wape(en_grid, r["dmu"], exp_dmu)
        if v is not None:
            print(f"  D/mu WAPE vs experiment [{tag}]: {v:.1f}%")
        v = wape(en_grid, r["alphaN"], exp_aN)
        if v is not None:
            print(f"  alpha/N WAPE vs experiment [{tag}]: {v:.1f}%")

    # ---- plot
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for tag, r in results:
        vw = wape(en_grid, r["w"], exp)
        vd = wape(en_grid, r["dmu"], exp_dmu)
        va = wape(en_grid, r["alphaN"], exp_aN)
        lw = tag + (f"  (WAPE {vw:.1f}%)" if vw is not None else "")
        ld = tag + (f"  (WAPE {vd:.1f}%)" if vd is not None else "")
        la = tag + (f"  (WAPE {va:.1f}%)" if va is not None else "")
        axs[0].plot(en_grid, r["w"], "-o", ms=3, label=lw)
        axs[1].plot(en_grid, r["dmu"], "-o", ms=3, label=ld)
        # alpha/N below ~1e-30 m^2 is numerical noise (physically zero ionization);
        # mask it so the log axis doesn't dramatize garbage at low E/N
        aN = np.where(r["alphaN"] > 1e-30, r["alphaN"], np.nan)
        axs[2].plot(en_grid, aN, "-o", ms=3, label=la)
    if exp is not None:
        axs[0].plot(exp[0], exp[1], "k^", ms=5, mfc="none", label="experiment")
    if exp_dmu is not None:
        axs[1].plot(exp_dmu[0], exp_dmu[1], "k^", ms=5, mfc="none", label="experiment")
    if exp_aN is not None:
        axs[2].plot(exp_aN[0], exp_aN[1], "k^", ms=5, mfc="none", label="experiment")
    for ax, yl in zip(
        axs,
        [
            "drift velocity w (m/s)",
            r"characteristic energy $D/\mu$ (eV)",
            r"reduced Townsend $\alpha/N$ (m$^2$)",
        ],
    ):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("E/N (Td)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    axs[2].set_ylim(1e-26, None)  # start where alpha/N is meaningful
    fig.suptitle("Swarm-parameter consistency (two-term Boltzmann, bolos)")
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)
    print(f"\nwrote {args.out}.csv and {args.out}.png")


if __name__ == "__main__":
    main()
