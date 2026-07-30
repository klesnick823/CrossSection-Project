#!/usr/bin/env python3
"""Convert a model excitation CSV into LXCat excitation blocks.

The output contains electronic-excitation channels in eV and m^2 and is intended to replace those channels in a complete LXCat set.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---

import argparse
import re
import sys

import numpy as np

A2_TO_M2 = 1e-20  # Angstrom^2 -> m^2
CHAN_RE = re.compile(r"^(ch|x|t)(\d+)_([0-9.]+)eV(?:_f([0-9.]+))?$")
KIND = {"ch": "dipole", "x": "forbidden", "t": "triplet"}


def read_model_csv(path):
    with open(path) as fh:
        names = fh.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    T = data[:, names.index("T_eV")]
    chans = []
    for j, n in enumerate(names):
        m = CHAN_RE.match(n)
        if m:
            chans.append(
                dict(
                    kind=KIND[m.group(1)],
                    W=float(m.group(3)),
                    f=(float(m.group(4)) if m.group(4) else None),
                    sigma=data[:, j],
                    name=n,
                )
            )
    return T, chans


def merge_degenerate(chans, tol=0.01):
    """Sum channels of the same kind with the same threshold (degenerate components)."""
    out = []
    for c in sorted(chans, key=lambda c: (c["kind"], c["W"])):
        if out and out[-1]["kind"] == c["kind"] and abs(out[-1]["W"] - c["W"]) < tol:
            out[-1]["sigma"] = out[-1]["sigma"] + c["sigma"]
            if c["f"]:
                out[-1]["f"] = (out[-1]["f"] or 0.0) + c["f"]
        else:
            out.append(dict(c))
    return out


def block(species, W, T, sigma_A2, tag, f=None):
    m = T >= W
    E = np.concatenate([[W], T[m]])
    S = np.concatenate([[0.0], sigma_A2[m]]) * A2_TO_M2
    lines = [
        "EXCITATION",
        f"{species} -> {species}*({W:.2f}eV)",
        f" {W:.6e}",
        f"SPECIES: e / {species}",
        f"PROCESS: E + {species} -> E + {species}*({W:.2f}eV), Excitation",
        f"PARAM.:  E = {W:.2f} eV",
        f"COMMENT: {tag} channel from the BEf/Ochkur ab initio model (excitation.py)"
        + (f"; f0 = {f:.4f}" if f else "")
        + ".",
        "COLUMNS: Energy (eV) | Cross section (m2)",
        "-----------------------------",
    ]
    lines += [f" {e:.6e}\t{s:.6e}" for e, s in zip(E, S)]
    lines.append("-----------------------------")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--species", required=True)
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument(
        "--include",
        default="dipole,forbidden,triplet",
        help="comma list of channel kinds (default: all)",
    )
    ap.add_argument(
        "--min-peak",
        type=float,
        default=1e-4,
        help="skip channels whose peak is below this (A^2, default 1e-4)",
    )
    args = ap.parse_args()
    kinds = set(args.include.split(","))
    T, chans = read_model_csv(args.csv)
    if not chans:
        sys.exit("no channel columns found (expected chN_/xN_/tN_ names from save_csv)")
    chans = merge_degenerate([c for c in chans if c["kind"] in kinds])
    chans = [c for c in chans if c["sigma"].max() >= args.min_peak]
    out = args.out or f"{args.species}_model_excitation.txt"
    with open(out, "w") as fh:
        fh.write(
            f"# Electronic-excitation cross sections for {args.species}, generated\n"
            f"# from the ab initio BEf/Ochkur model output ({args.csv}).\n"
            f"# {len(chans)} channels; units eV / m^2. Merge into a complete base\n"
            f"# set with swarm_check.py (this file has NO elastic/ionization).\n\n"
        )
        fh.write(
            "\n\n".join(
                block(args.species, c["W"], T, c["sigma"], c["kind"], c["f"])
                for c in chans
            )
        )
        fh.write("\n")
    print(f"wrote {len(chans)} EXCITATION blocks to {out}")
    for c in chans:
        print(f"  {c['kind']:>9}  W={c['W']:6.2f} eV  peak={c['sigma'].max():.4f} A^2")


if __name__ == "__main__":
    main()
