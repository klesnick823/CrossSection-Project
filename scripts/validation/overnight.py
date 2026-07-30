#!/usr/bin/env python3
"""Run long ionization checks and convergence jobs independently.

Outputs are written under ``validation_data/overnight``.
"""

import os
import sys
import time
import datetime
import traceback
import subprocess

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(PROJECT_ROOT)
RESULTS = os.path.join(PROJECT_ROOT, "validation_data", "overnight")
os.makedirs(RESULTS, exist_ok=True)

_t_start = time.time()
_summary = []


def log(msg):
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    el = time.time() - _t_start
    print(f"[{stamp} +{el/3600:5.2f}h] {msg}", flush=True)


def task(name):
    """decorator: run a task isolated, timed, and recorded in the summary."""

    def wrap(fn):
        def run():
            log(f"==== START {name} ====")
            t0 = time.time()
            try:
                fn()
                _summary.append((name, "ok", time.time() - t0))
                log(f"==== DONE  {name}  ({(time.time()-t0)/60:.1f} min) ====")
            except Exception:
                _summary.append((name, "FAILED", time.time() - t0))
                log(f"==== FAILED {name} ====\n{traceback.format_exc()}")

        return run

    return wrap


def _sh(cmd):
    """run a subprocess in the same (venv) interpreter, streaming output into this log."""
    log("  $ " + " ".join(cmd))
    r = subprocess.run([sys.executable, *cmd[1:]] if cmd[0] == "python" else cmd)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}")


# ----------------------------------------------------------------------------
@task("radicals (OH, O) -- ab-initio, no experimental reference")
def radicals():
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from calculate import ionization_cross_section

    # (name, SMILES, spin=2S):  OH doublet (2S=1), atomic O ground state 3P (2S=2)
    RAD = [("OH", "[OH]", 1), ("O", "[O]", 2)]
    T = np.logspace(np.log10(14.0), 3, 200)  # eV

    for name, smi, spin in RAD:
        log(f"  {name} (spin 2S={spin}) ...")
        try:
            res = ionization_cross_section(
                smi, T, level="hybrid", spin=spin, verbose=True
            )
            np.savez(
                os.path.join(RESULTS, f"radical_{name}.npz"),
                T=T,
                sigma=res.sigma,
                bed=res.bed,
                gos_bed=res.gos_bed,
                level=res.level,
                ip_eV=(res.info or {}).get("ip_eV", np.nan),
                response=(res.info or {}).get("response", ""),
            )
            ipk = float(np.nanmax(res.sigma))
            log(
                f"  {name}: selected={res.level}  peak {ipk:.3f} @ {T[np.argmax(res.sigma)]:.0f} eV"
                f"  response={(res.info or {}).get('response','')}"
            )
            # quick figure (no experiment to compare; just the model curves)
            fig, ax = plt.subplots(figsize=(7, 4.6))
            if res.bed is not None:
                ax.plot(T, res.bed, "k-", lw=2, label="BED")
            if res.gos_bed is not None:
                ax.plot(T, res.gos_bed, color="#08519c", ls="--", lw=2, label="GOS-BED")
            ax.plot(
                T,
                res.sigma,
                color="#cc0000",
                lw=1.2,
                ls=":",
                label=f"selected ({res.level})",
            )
            ax.set_xscale("log")
            ax.set_xlabel("incident electron energy T (eV)")
            ax.set_ylabel(r"$\sigma$ (10$^{-20}$ m$^2$)")
            ax.set_title(f"electron-impact ionization: {name}  (ab initio, no expt)")
            ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
            ax.grid(alpha=0.3)
            ax.set_ylim(0, None)
            fig.tight_layout()
            fig.savefig(os.path.join(RESULTS, f"radical_{name}.png"), dpi=140)
            plt.close(fig)
        except Exception:
            log(f"  {name}: FAILED\n{traceback.format_exc()}")  # isolate per-radical


# ----------------------------------------------------------------------------
@task("ndiffuse convergence (CH4, NH3, CO, N2O)")
def ndiffuse():
    for mol in ["CH4", "NH3", "CO", "N2O"]:
        try:
            _sh(["python", "-m", "scripts.validation.convergence", "ndiffuse", mol])
        except Exception:
            log(f"  ndiffuse {mol} FAILED\n{traceback.format_exc()}")


# ----------------------------------------------------------------------------
@task("beta (even-tempered ratio) sweep on CO2")
def beta():
    _sh(
        [
            "python",
            "-m",
            "scripts.validation.convergence",
            "beta",
            "CO2",
            "2.0",
            "2.5",
            "3.0",
            "3.5",
        ]
    )


def main():
    log(f"overnight battery starting; python={sys.executable}")
    radicals()
    ndiffuse()
    beta()
    log("==== SUMMARY ====")
    for name, status, dt in _summary:
        log(f"  {status:7s}  {dt/60:6.1f} min   {name}")
    log(f"total wall time {(time.time()-_t_start)/3600:.2f} h; results in {RESULTS}")


if __name__ == "__main__":
    main()
