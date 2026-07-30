#!/usr/bin/env python3
"""Generate excitation validation data and comparison plots.

Species settings come from ``xsec.species``.
"""

import argparse
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

from excitation import save_csv, plot_cross_section
import excitation_experiment as xdata
from xsec.species import DEFAULT_T_EV, MOLECULES

DATA_DIR = os.path.join(PROJECT_ROOT, "validation_data", "excitation data")
PLOT_DIR = os.path.join(PROJECT_ROOT, "validation_plots", "excitation data")
T = DEFAULT_T_EV


def run(selection=None):
    from xsec.pipeline import excitation_cross_section

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    rows = [m for m in MOLECULES if selection is None or m[0] in selection]
    results = []
    metrics = []
    matched = []
    hdr = (
        f"{'species':>6} {'IP(eV)':>7} {'chans':>6} {'peak(A^2)':>10} {'@E(eV)':>7} "
        f"{'expt pk':>8} {'WAPE':>6}  status"
    )
    print(hdr + "\n" + "-" * len(hdr))
    for label, *_ in rows:
        try:
            res = excitation_cross_section(label, T)
            if res.n_channels == 0:  # no dipole channel below the IP
                print(
                    f"{label:>6} {res.IP_eV:>7.2f} {0:>6} {'-':>10} {'-':>7} {'-':>8} "
                    f"{'-':>6}  NO sub-IP channels (basis can't reach the excited states?)"
                )
                continue
            save_csv(res, os.path.join(DATA_DIR, f"{label}_excitation.csv"))

            # -------- evaluated experimental data (if the reviews provide an ICS) --------
            exp = xdata.allowed_sum(label, with_unc=True)
            w = xdata.wape(T, res.sigma, label)
            if label in xdata.EXPERIMENT:
                xdata.save_experiment_csv(
                    label, os.path.join(DATA_DIR, f"{label}_experiment.csv")
                )
            elabel = "evaluated data (dipole-allowed sum)"
            if exp is not None and w:
                elabel += f"  [WAPE {w[0]:.0f}%]"
            plot_cross_section(
                res,
                os.path.join(PLOT_DIR, f"{label}_excitation.png"),
                expt=exp,
                expt_label=elabel,
            )

            pk = float(res.sigma.max())
            pe = T[int(np.argmax(res.sigma))]
            if exp is not None:
                epk = float(np.nanmax(exp[1]))
                wtxt = f"{w[0]:5.1f}%" if w else "     -"
                print(
                    f"{label:>6} {res.IP_eV:>7.2f} {res.n_channels:>6} {pk:>10.3f} "
                    f"{pe:>7.0f} {epk:>8.3f} {wtxt:>6}  ok"
                )
                metrics.append(
                    (
                        label,
                        res.IP_eV,
                        res.n_channels,
                        pk,
                        pe,
                        epk,
                        pk / epk if epk > 0 else np.nan,
                        w[0] if w else np.nan,
                        w[1] if w else 0,
                        xdata.EXPERIMENT[label]["source"],
                    )
                )
                # per-state: evaluated states optimally assigned to model channels
                # (energy + intensity + degeneracy pattern + dipole polarization)
                for r in xdata.state_matched(
                    label,
                    res.transitions,
                    res.IP_eV,
                    curves=res.channel_curves,
                    T_eV=T,
                    dipoles=res.dipoles,
                ):
                    if r["W_model"] is None:
                        print(
                            f"       > {r['state']:<22} W {r['W_expt']:5.2f} -> "
                            f"no model channel (weak/missing in TDDFT window)"
                        )
                    else:
                        print(
                            f"       > {r['state']:<22} W {r['W_expt']:5.2f} -> "
                            f"{r['W_model']:5.2f} eV  f={r['f_model']:.3f}  "
                            f"peak {r['peak_model']:.3f}/{r['peak_expt']:.3f} A^2  "
                            f"WAPE {r['wape']:5.1f}%"
                        )
                    matched.append(
                        (
                            label,
                            r["state"],
                            r["W_expt"],
                            r["W_model"],
                            r["f_model"],
                            r["peak_model"],
                            r["peak_expt"],
                            r["wape"],
                            r["n"],
                        )
                    )
                # dipole-forbidden singlets vs evaluated tables (N2O B1Delta)
                for r in xdata.triplet_matched(
                    label, res.forbidden, T, tag="(forbidden)"
                ):
                    if r["W_model"] is None:
                        print(
                            f"       > {r['state']:<22} W {r['W_expt']:5.2f} -> "
                            f"no model forbidden channel (none within 1.2 eV)"
                        )
                    else:
                        print(
                            f"       > {r['state']:<22} W {r['W_expt']:5.2f} -> "
                            f"{r['W_model']:5.2f} eV  "
                            f"peak {r['peak_model']:.3f}/{r['peak_expt']:.3f} A^2  "
                            f"WAPE {r['wape']:5.1f}%"
                        )
                    matched.append(
                        (
                            label,
                            r["state"],
                            r["W_expt"],
                            r["W_model"],
                            None,
                            r["peak_model"],
                            r["peak_expt"],
                            r["wape"],
                            r["n"],
                        )
                    )
                # spin-forbidden channels vs evaluated triplet tables (CO only for now).
                # NOTE: first-order exchange is ~2-3x low at valence-triplet peaks.
                # dW_max=1.2 (default): TDA puts CO a'3Sigma+ at 8.29 eV vs evaluated 6.86 --
                # a 1.43 eV error, OUTSIDE 1.2 eV, so it correctly reports "no match" rather
                # than force-pairing a wrong state (which produced a spurious 138% WAPE at 1.6).
                for r in xdata.triplet_matched(label, res.triplets, T, dW_max=1.2):
                    if r["W_model"] is None:
                        print(
                            f"       > {r['state']:<22} W {r['W_expt']:5.2f} -> "
                            f"no model triplet channel (none within 1.2 eV)"
                        )
                    else:
                        print(
                            f"       > {r['state']:<22} W {r['W_expt']:5.2f} -> "
                            f"{r['W_model']:5.2f} eV  "
                            f"peak {r['peak_model']:.3f}/{r['peak_expt']:.3f} A^2  "
                            f"WAPE {r['wape']:5.1f}%"
                        )
                    matched.append(
                        (
                            label,
                            r["state"],
                            r["W_expt"],
                            r["W_model"],
                            None,
                            r["peak_model"],
                            r["peak_expt"],
                            r["wape"],
                            r["n"],
                        )
                    )
            else:
                why = xdata.UNAVAILABLE.get(label, "no evaluated data")
                print(
                    f"{label:>6} {res.IP_eV:>7.2f} {res.n_channels:>6} {pk:>10.3f} "
                    f"{pe:>7.0f} {'-':>8} {'-':>6}  ok ({why})"
                )
            results.append((label, res, w[0] if (exp is not None and w) else None))
        except Exception as e:
            print(
                f"{label:>6} {'-':>7} {'-':>6} {'-':>10} {'-':>7} {'-':>8} {'-':>6}  "
                f"FAILED: {type(e).__name__}: {str(e)[:45]}"
            )
    if results:
        _overview(results)
        _summary_csv(results)
        if metrics:
            _metrics_csv(metrics)
        if matched:
            _matched_csv(matched)
        print(
            f"\nwrote {len(results)}/{len(rows)} species under 'validation_data/' and 'validation_plots/'"
        )
    return results


def _overview(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    for label, res, wp in results:
        tag = f", WAPE {wp:.0f}%" if wp is not None else ""
        (line,) = ax.plot(
            T,
            res.sigma,
            lw=1.9,
            label=f"{label}  ({res.sigma.max():.2f} $\\rm\\AA^2${tag})",
        )
        exp = xdata.allowed_sum(label, with_unc=True)
        if exp is not None:  # evaluated dipole-allowed sum, same color
            ax.plot(exp[0], exp[1], "--", lw=1.3, alpha=0.8, color=line.get_color())
            if exp[2] is not None:  # stated-uncertainty band
                ax.fill_between(
                    exp[0],
                    exp[1] - exp[2],
                    exp[1] + exp[2],
                    color=line.get_color(),
                    alpha=0.10,
                    lw=0,
                )
    ax.plot([], [], "k--", lw=1.3, label="evaluated data (dashed)")
    ax.set_xscale("log")
    ax.set_xlim(T.min(), T.max())
    ax.set_ylim(0, None)
    ax.set_xlabel("incident electron energy  T  (eV)")
    ax.set_ylabel(r"dipole-allowed excitation  $\sigma$  ($\rm\AA^2$)")
    ax.set_title("Electron-impact excitation (BEf-scaling) vs evaluated data")
    ax.legend(fontsize=8, ncol=2, framealpha=0.9)
    ax.grid(which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "excitation_overview.png"), dpi=150)
    plt.close(fig)


def _summary_csv(results):
    cols = [T]
    names = ["T_eV"]
    for label, res, _ in results:
        cols.append(res.sigma)
        names.append(f"{label}_A2")
    np.savetxt(
        os.path.join(DATA_DIR, "excitation_summary.csv"),
        np.column_stack(cols),
        delimiter=",",
        header=",".join(names),
        comments="",
    )


def _matched_csv(matched):
    path = os.path.join(DATA_DIR, "excitation_state_matched.csv")
    with open(path, "w") as fh:
        fh.write(
            "species,state,W_expt_eV,W_model_eV,f_model,peak_model_A2,peak_expt_A2,"
            "WAPE_pct,n_expt_pts\n"
        )
        for m in matched:
            fh.write(",".join(str(x) for x in m) + "\n")


def _metrics_csv(metrics):
    path = os.path.join(DATA_DIR, "excitation_vs_experiment.csv")
    with open(path, "w") as fh:
        fh.write(
            "species,IP_eV,n_channels,peak_model_A2,peak_model_eV,peak_expt_A2,"
            "peak_ratio,WAPE_pct,n_expt_pts,source\n"
        )
        for m in metrics:
            fh.write(",".join(str(x) for x in m[:-1]) + f',"{m[-1]}"\n')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("species", nargs="*", choices=sorted(m[0] for m in MOLECULES))
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    try:
        import rdkit, pyscf  # noqa: F401
    except ImportError as e:
        sys.exit(
            f"missing dependency: {e.name}. Activate your venv and/or pip install rdkit pyscf."
        )
    run(set(args.species) or None)
