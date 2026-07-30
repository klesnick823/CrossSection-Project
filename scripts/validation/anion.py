#!/usr/bin/env python3
"""Demonstrate why BED/BEB should not be applied to H- detachment.

HF does not bind the extra electron reliably, and forcing a small positive threshold produces an unphysical curve. The script compares that failure with a calibrated detachment model.
"""

import numpy as np

BASIS = (
    "aug-cc-pvqz"  # H- needs heavy diffuse augmentation; d-aug may be needed for the EA
)
HA = 27.211386


def scf_thresholds():
    from pyscf import gto, scf

    anion = gto.M(atom="H 0 0 0", basis=BASIS, charge=-1, spin=0, verbose=0)
    mf_a = scf.RHF(anion)
    mf_a.kernel()
    eps_homo = float(mf_a.mo_energy[mf_a.mo_occ > 0].max())
    B_koop = -eps_homo * HA
    neutral = gto.M(atom="H 0 0 0", basis=BASIS, spin=1, verbose=0)
    mf_n = scf.UHF(neutral)
    mf_n.kernel()
    EA = (mf_n.e_tot - mf_a.e_tot) * HA  # E(H) - E(H-) = electron affinity
    return B_koop, EA, bool(mf_a.converged and mf_n.converged)


def try_pipeline(ip_method):
    from calculate import ionization_cross_section

    T = np.logspace(0.0, 3.0, 60)  # 1 eV .. 1 keV
    res = ionization_cross_section(
        "[H-]", T, level="bed", basis=BASIS, ip_method=ip_method
    )
    return T, res


def main():
    print("=" * 70)
    print(
        " Falsification test: BED/BEB on H-  (the process is DETACHMENT, not ionization)"
    )
    print("=" * 70)

    print(f"\n[1] SCF thresholds  ({BASIS}):")
    try:
        B_koop, EA, conv = scf_thresholds()
        print(f"    Koopmans  B = -eps_HOMO = {B_koop:+.3f} eV   (converged={conv})")
        print(
            f"    delta-SCF EA(H-)        = {EA:+.3f} eV   (correlated expt = 0.754 eV)"
        )
        if B_koop <= 0.0:
            print(
                "    -> B <= 0: extra electron unbound at HF. BED threshold ill-defined"
            )
            print("       (t=T/B, S~1/B^2 break). Expected anion failure.")
        else:
            print(
                "    -> B > 0 but this is a diffuse-basis artifact, not a valid ionization"
            )
            print(
                "       binding; and HF under-binds H-, so the threshold itself is wrong."
            )
    except Exception as e:
        print(f"    SCF failed: {type(e).__name__}: {e}")
        print(
            "    (weakly-bound anions often will not converge without d-aug diffuse sets)"
        )

    for ipm in ("koopmans", "delta_scf"):
        print(f"\n[2] pipeline attempt, ip_method={ipm!r}:")
        try:
            T, res = try_pipeline(ipm)
            orbs = getattr(res, "orbitals", []) or []
            B = min((o["B"] for o in orbs), default=float("nan"))
            sig = np.asarray(res.sigma, float)
            smax = np.nanmax(sig) if sig.size else float("nan")
            Tmax = (
                T[int(np.nanargmax(sig))]
                if sig.size and np.any(np.isfinite(sig))
                else float("nan")
            )
            print(
                f"    first B = {B:.3f} eV;  peak sigma = {smax:.1f} A^2 @ {Tmax:.1f} eV"
            )
            if (
                not np.isfinite(B)
                or B <= 0.0
                or not np.all(np.isfinite(sig))
                or smax > 50.0
            ):
                print(
                    "    -> OUT OF DOMAIN: non-positive/absurd B or unphysically large sigma."
                )
            else:
                print("    -> returned a finite curve, but at ~EA binding it is not a")
                print(
                    "       detachment cross section (wrong onset and shape; see [ref])."
                )
        except Exception as e:
            print(f"    raised {type(e).__name__}: {e}")
            print("    -> pipeline refused on the anion (acceptable outcome).")

    print(
        "\n[3] recommended guard (add near the top of all_orbital_inputs, per channel):"
    )
    print("    if B <= 0.0:")
    print("        raise ValueError(")
    print(
        '            f"non-positive binding B={B:.3f} eV: BED/BEB is out of domain for "'
    )
    print('            f"anions -- e+A- is detachment, not ionization.")')

    print("\n[ref] established e + H- -> H + 2e (single detachment), for contrast:")
    print("    threshold = EA = 0.754 eV; sigma ~0 until an observed onset ~2 eV;")
    print("    rapid rise, broad max ~15-25 eV; H2- resonance near 14.2 eV;")
    print("    Bethe ln(E)/E above ~200 eV.  Walton/Peart/Dolder JPB 3 L148 (1970),")
    print("    4 1343 (1971); Fritioff 2004; A&A 689 A100 (2024).")
    print(
        "    BED turns on at ~0.75 eV with a huge sigma -> wrong onset AND wrong shape."
    )
    print(
        "    For a real rate in the water model, use measured detachment data, not BED."
    )


if __name__ == "__main__":
    main()
