#!/usr/bin/env python3
"""Compare model and LXCat excitation sets with available swarm data.

Incomplete species are skipped and outputs go to ``swarm_output``.
"""

import argparse
import os
import sys

import numpy as np

# Reuse the single-gas implementation.
from scripts.analysis import swarm_check as sc

# ============================================================================================
# configuration -- edit to match your file layout and the target names in your base sets
# ============================================================================================
# label -> gas-name as it appears in the LXCat base set (bolos keys targets by this exact name)
GAS = {
    "H2O": "H2O",
    "CO": "CO",
    "CO2": "CO2",
    "CH4": "CH4",
    "NO": "NO",
    "NO2": "NO2",
    "N2O": "N2O",
    "NH3": "NH3",
    "Xe": "Xe",
}
# The harness searches these directories (in order) for each file, so it works whether your
# data lives in experimental/excited, experimental/excitation, experimental/, or the root.
SEARCH_DIRS = [
    "experimental/excited",
    "experimental/excitation",
    "experimental",
    "excited",
    "excitation",
    ".",
]
MODEL_DIRS = [
    ".",
    "model_output/data",
    "experimental/excited",
    "experimental/excitation",
]
OUT_DIR = "swarm_output"
EN = "0.1:1300:48"  # spans CO2 D/mu (0.1-6), w (12-1260), alpha/N (126-1120) Td
EMAX = 80.0  # energy-grid top (eV)
CONSISTENCY_TOL = 3.0  # %, |WAPE_model - WAPE_base| below this is "consistent"


def _find(fnames, dirs):
    """First existing path (dir x fname), else the first candidate -- a real, missing path so
    the skip message stays informative."""
    cands = [os.path.join(d, fn) for d in dirs for fn in fnames]
    return next((c for c in cands if os.path.exists(c)), cands[0])


def _paths(label):
    return dict(
        base=_find([f"{label}_base.txt", f"LXCat_{label}_base.txt"], SEARCH_DIRS),
        model=_find([f"{label}_model_excitation.txt"], MODEL_DIRS),
        w=_find([f"{label}_w.csv"], SEARCH_DIRS),
        dmu=_find([f"{label}_dmu.csv"], SEARCH_DIRS),
        aN=_find([f"{label}_alphaN.csv"], SEARCH_DIRS),
    )


def _read(path):
    return sc.read_swarm_csv(path) if os.path.exists(path) else None


# ============================================================================================
# per-species run
# ============================================================================================
def run_species(label, en_grid):
    p = _paths(label)
    gas = GAS.get(label, label)
    if not os.path.exists(p["base"]):
        print(f"{label:>5}: no base set at {p['base']} -- skipped")
        return None
    base_text = open(p["base"]).read()
    print(f"{label:>5}: solving base set ({gas}) ...")
    base = sc.solve_set(sc.build_variant(base_text), gas, en_grid, emax=EMAX)

    model = None
    if os.path.exists(p["model"]):
        print(f"{label:>5}: solving with model excitation swapped in ...")
        var = sc.build_variant(base_text, open(p["model"]).read())
        with open(os.path.join(OUT_DIR, f"{label}_swapped_set.txt"), "w") as fh:
            fh.write(var)
        model = sc.solve_set(var, gas, en_grid, emax=EMAX)
    else:
        print(f"{label:>5}: no model excitation at {p['model']} -- base only")

    exp = {"w": _read(p["w"]), "dmu": _read(p["dmu"]), "alphaN": _read(p["aN"])}
    _write_csv(label, en_grid, base, model)
    _plot(label, en_grid, base, model, exp)

    row = {"species": label}
    for key in ("w", "dmu", "alphaN"):
        wb = sc.wape(en_grid, base[key], exp[key])
        wm = sc.wape(en_grid, model[key], exp[key]) if model is not None else None
        row[f"{key}_base"] = wb
        row[f"{key}_model"] = wm
        row[f"{key}_delta"] = (
            abs(wm - wb) if (wb is not None and wm is not None) else None
        )
    return row


def _write_csv(label, en, base, model):
    cols, names = [en], ["EN_Td"]
    for tag, r in (("base", base), ("model", model)):
        if r is None:
            continue
        cols += [r["w"], r["mean_energy"], r["dmu"], r["alphaN"]]
        names += [f"w_{tag}_ms", f"meaneV_{tag}", f"Dmu_{tag}_eV", f"alphaN_{tag}_m2"]
    np.savetxt(
        os.path.join(OUT_DIR, f"{label}_swarm.csv"),
        np.column_stack(cols),
        delimiter=",",
        header=",".join(names),
        comments="",
    )


def _plot(label, en, base, model, exp):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    series = [("base set", base)] + (
        [("model excitation", model)] if model is not None else []
    )
    for tag, r in series:
        vw = sc.wape(en, r["w"], exp["w"])
        vd = sc.wape(en, r["dmu"], exp["dmu"])
        va = sc.wape(en, r["alphaN"], exp["alphaN"])
        axs[0].plot(
            en,
            r["w"],
            "-o",
            ms=3,
            label=tag + (f"  (WAPE {vw:.1f}%)" if vw is not None else ""),
        )
        axs[1].plot(
            en,
            r["dmu"],
            "-o",
            ms=3,
            label=tag + (f"  (WAPE {vd:.1f}%)" if vd is not None else ""),
        )
        aN = np.where(
            r["alphaN"] > 1e-30, r["alphaN"], np.nan
        )  # mask numerical-zero ionization
        axs[2].plot(
            en,
            aN,
            "-o",
            ms=3,
            label=tag + (f"  (WAPE {va:.1f}%)" if va is not None else ""),
        )
    for ax, key in zip(axs, ("w", "dmu", "alphaN")):
        if exp[key] is not None:
            ax.plot(
                exp[key][0], exp[key][1], "k^", ms=5, mfc="none", label="experiment"
            )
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
    axs[2].set_ylim(1e-26, None)
    fig.suptitle(f"{label}: swarm-parameter consistency (two-term Boltzmann, bolos)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{label}_swarm.png"), dpi=150)
    plt.close(fig)


# ============================================================================================
# summary
# ============================================================================================
def _summary(rows):
    keys = ("w", "dmu", "alphaN")
    path = os.path.join(OUT_DIR, "summary.csv")
    with open(path, "w") as fh:
        fh.write(
            "species,"
            + ",".join(f"{k}_base,{k}_model,{k}_delta" for k in keys)
            + ",consistent\n"
        )
        for r in rows:
            deltas = [r[f"{k}_delta"] for k in keys if r[f"{k}_delta"] is not None]
            ok = (
                "yes"
                if deltas and max(deltas) <= CONSISTENCY_TOL
                else ("n/a" if not deltas else "CHECK")
            )
            fh.write(
                r["species"]
                + ","
                + ",".join(
                    f"{_f(r[f'{k}_base'])},{_f(r[f'{k}_model'])},{_f(r[f'{k}_delta'])}"
                    for k in keys
                )
                + f",{ok}\n"
            )

    hdr = f"{'species':>6}  {'param':>7}  {'WAPE base':>10}  {'WAPE model':>11}  {'|delta|':>8}  verdict"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for r in rows:
        for k, lab in zip(keys, ("w", "D/mu", "alpha/N")):
            wb, wm, dl = r[f"{k}_base"], r[f"{k}_model"], r[f"{k}_delta"]
            if wb is None and wm is None:
                continue
            verdict = (
                ""
                if dl is None
                else ("consistent" if dl <= CONSISTENCY_TOL else "CHECK")
            )
            print(
                f"{r['species']:>6}  {lab:>7}  {_f(wb,'%'):>10}  {_f(wm,'%'):>11}  "
                f"{_f(dl):>8}  {verdict}"
            )
    print(f"\nwrote {path} and per-species plots/data under '{OUT_DIR}/'")


def _f(v, suffix=""):
    return "-" if v is None else f"{v:.1f}{suffix}"


# ============================================================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("species", nargs="*", choices=sorted(GAS))
    parser.add_argument(
        "--selftest", action="store_true", help="run the Reid-ramp smoke test"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.selftest:
        en = np.array([6.0, 12.0, 24.0])
        r = sc.solve_set(sc.REID, "Reid", en, emax=6.0, ncells=200)
        ok = np.all(np.isfinite(r["w"])) and np.all(np.diff(r["w"]) > 0)
        for e, w in zip(en, r["w"]):
            print(f"  E/N={e:5.1f} Td  w={w:.4e} m/s")
        print("selftest:", "ok" if ok else "FAILED")
        return 0 if ok else 1

    sel = set(args.species) or None
    lo, hi, n = EN.split(":")
    en_grid = np.logspace(np.log10(float(lo)), np.log10(float(hi)), int(n))
    os.makedirs(OUT_DIR, exist_ok=True)

    labels = [l for l in GAS if sel is None or l in sel]
    rows = []
    for label in labels:
        try:
            row = run_species(label, en_grid)
        except SystemExit as e:  # solve_set exits on a bad target name
            print(f"{label:>5}: {e}")
            row = None
        except Exception as e:
            print(f"{label:>5}: FAILED ({type(e).__name__}: {str(e)[:60]})")
            row = None
        if row is not None:
            rows.append(row)
    if rows:
        _summary(rows)
    else:
        print(
            "no species ran -- check that <label>_base.txt files exist in one of "
            f"{SEARCH_DIRS} and that GAS names match the targets in those sets."
        )
    return 0


if __name__ == "__main__":
    try:
        import bolos  # noqa: F401
    except ImportError:
        sys.exit(
            "missing dependency: bolos. Activate your venv and/or pip install bolos."
        )
    sys.exit(main())
