#!/usr/bin/env python3
"""Export Maxwellian rate tables from model cross-section CSVs.

Excitation may be lumped or written per channel. Ionization is written separately; elastic rates must come from another source.
"""

import argparse
import os
import re
import sys

import numpy as np

from rate_coeffs import maxwell_rate

CHAN_RE = re.compile(r"^(ch|x|t)(\d+)_([0-9.]+)eV(?:_f([0-9.]+))?$")


def read_excitation(path):
    """(E_eV, [(W, sigma_A2), ...]) -- per-channel threshold and curve from save_csv."""
    with open(path) as fh:
        names = fh.readline().strip().split(",")
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    E = d[:, names.index("T_eV")]
    chans = []
    for j, n in enumerate(names):
        m = CHAN_RE.match(n)
        if m:
            chans.append((float(m.group(3)), d[:, j]))
    return E, chans


def read_ionization(path, col="sigma"):
    with open(path) as fh:
        names = fh.readline().strip().split(",")
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    if col not in names:
        sys.exit(f"ionization column '{col}' not in {names}")
    return d[:, names.index("T_eV")], d[:, names.index(col)]


def _grid(spec):
    lo, hi, n = spec.split(":")
    return np.linspace(float(lo), float(hi), int(n))


def _write(path, Te, k):
    with open(path, "w") as fh:
        fh.write("Te_eV,k_m3s\n")
        for t, kk in zip(Te, k):
            fh.write(f"{t:.6e},{kk:.6e}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--species", required=True)
    ap.add_argument("--exc", help="excitation CSV (excitation.save_csv)")
    ap.add_argument("--ion", help="ionization CSV (cross_section.write_csv)")
    ap.add_argument("--ion-col", default="sigma")
    ap.add_argument(
        "--te", default="1:60:60", help="Te grid eV as min:max:n (default 1:60:60)"
    )
    ap.add_argument(
        "--per-channel",
        action="store_true",
        help="one excitation file per channel instead of the summed lump",
    )
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    if not (args.exc or args.ion):
        ap.error("give --exc, --ion, or both")
    Te = _grid(args.te)
    os.makedirs(args.outdir, exist_ok=True)
    sp = args.species

    # ---- energy-grid adequacy check: k(Te) needs sigma out to ~10*max(Te) ----
    def _check(E, what):
        if E.max() < 10 * Te.max():
            print(
                f"  WARNING: {what} energy grid ends at {E.max():.0f} eV but Te_max="
                f"{Te.max():.0f} eV needs ~{10*Te.max():.0f} eV; high-Te rates truncate."
            )

    reactions = []
    if args.exc:
        E, chans = read_excitation(args.exc)
        if not chans:
            sys.exit("no excitation channel columns (chN_/xN_/tN_) found")
        _check(E, "excitation")
        if args.per_channel:
            for W, sig in sorted(chans):
                k = maxwell_rate(E, sig, Te)
                p = os.path.join(args.outdir, f"excitation_{sp}_{W:.2f}eV.csv")
                _write(p, Te, k)
                print(f"wrote {p}  (peak k={k.max():.3e} m3/s)")
        sig_tot = np.sum([s for _, s in chans], axis=0)
        k_exc = maxwell_rate(E, sig_tot, Te)
        p = os.path.join(args.outdir, f"excitation_{sp}.csv")
        _write(p, Te, k_exc)
        # rate-weighted mean threshold at mid-grid, for the config's energy_eV
        Tmid = Te[len(Te) // 2]
        num = sum(W * maxwell_rate(E, s, [Tmid])[0] for W, s in chans)
        den = sum(maxwell_rate(E, s, [Tmid])[0] for _, s in chans)
        Wbar = num / den if den > 0 else min(W for W, _ in chans)
        print(
            f"wrote {p}  (lumped {len(chans)} channels; peak k={k_exc.max():.3e} m3/s)"
        )
        print(
            f"  rate-weighted mean threshold <W> = {Wbar:.2f} eV  (at Te={Tmid:.0f} eV)"
        )
        reactions.append(("excitation", f"excitation_{sp}.csv", Wbar))

    if args.ion:
        Ei, sig_i = read_ionization(args.ion, args.ion_col)
        _check(Ei, "ionization")
        k_ion = maxwell_rate(Ei, sig_i, Te)
        ip = float(Ei[sig_i > 0].min()) if (sig_i > 0).any() else float(Ei.min())
        p = os.path.join(args.outdir, f"ionization_{sp}.csv")
        _write(p, Te, k_ion)
        print(f"wrote {p}  (peak k={k_ion.max():.3e} m3/s; threshold {ip:.2f} eV)")
        reactions.append(("ionization", f"ionization_{sp}.csv", ip))

    # ---- ready-to-paste TOML ----
    print("\n# ---- paste into your reactions config ----")
    for kind, fname, W in reactions:
        if kind == "excitation":
            print(
                f'[[reactions]]\ntype = "excitation"\nenergy_eV = {W:.2f}\n'
                f'target_species = "{sp}"\nrate_coeff_file = "{fname}"\n'
            )
        else:
            print(
                f'[[reactions]]\ntype = "electron_impact"\n'
                f'equation = "{sp} + e -> {sp}(+) + 2e"\nrate_coeff_file = "{fname}"\n'
            )


if __name__ == "__main__":
    main()
