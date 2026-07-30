#!/usr/bin/env python3
"""Run convergence studies for the GOS-BED pipeline.

Production-curve sweeps cover diffuse functions, spacing, reference method, and ionization threshold. Sphere, K-grid, and Bethe-sum studies check the GOS intermediates and basis.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

if __name__ == "__main__":  # relaunch under the venv that has numpy/pyscf
    try:
        import numpy  # noqa: F401
    except ModuleNotFoundError:
        if os.environ.get("_CV_VENV_RELAUNCH") == "1":
            sys.exit(
                "scripts.validation.convergence: numpy still missing after venv switch; "
                "pip install numpy matplotlib pyscf rdkit"
            )
        import glob

        _here = PROJECT_ROOT
        _cands = []
        for _v in ("venv", ".venv", "env"):
            _cands += sorted(glob.glob(os.path.join(_here, _v, "bin", "python*")))
        _env = dict(os.environ, _CV_VENV_RELAUNCH="1")
        for _py in _cands:
            try:
                os.execve(_py, [_py, os.path.abspath(__file__), *sys.argv[1:]], _env)
            except OSError:
                continue
        sys.exit(
            "scripts.validation.convergence: no working venv python found under "
            + _here
        )

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = PROJECT_ROOT
sys.path.insert(0, HERE)
from calculate.gos import gos_born_cross_section
from calculate.validation import validate_bethe_sum_mol

# reuse the embedded experiment data, WAPE, molecule list, and GOS defaults
from scripts.validation.ionization import (
    MOLECULES,
    _get_expt,
    _wape_curve,
    GOS_BASIS,
    GOS_NDIFFUSE,
    GOS_SPHERE_L,
    GOS_IP_METHOD,
    GOS_IP_EV,
    GOS_XC,
    GOS_NSTATES,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "validation_data", "convergence")
GOS_OK = {m["key"] for m in MOLECULES if m["key"] not in ("Xe",)}  # all-electron only


def _spec(key):
    for m in MOLECULES:
        if m["key"] == key:
            return m
    raise SystemExit(f"unknown species {key!r}; choose from {sorted(GOS_OK)}")


def _Tgrid():
    return np.logspace(np.log10(13.0), 3, 400)  # eV; from below the lowest IP to 1 keV


def _run(key, **overrides):
    """One GOS run with the given parameter overrides; returns (T, direct, ochkur, gosbed,
    thr_eV). Defaults come from the ionization validation workflow's production settings.
    """
    spec = _spec(key)
    T = _Tgrid()
    kw = dict(
        basis=GOS_BASIS,
        n_diffuse=GOS_NDIFFUSE,
        sphere_L=GOS_SPHERE_L,
        ip_method=GOS_IP_METHOD,
        ip_eV=GOS_IP_EV.get(key),
        xc=GOS_XC,
        nstates=GOS_NSTATES,
        spin=spec["kw"].get("spin"),
        exchange="all",
        verbose=True,
    )
    kw.update(overrides)
    (sd, sx, sb), info = gos_born_cross_section(spec["smiles"], T, **kw)
    return T, sd, sx, sb, float(info["ip_eV"])


def _wapes(key, T, sd, sx, sb, thr):
    expt = _get_expt(key)
    return (
        _wape_curve(T, sb, expt, thr),  # GOS-BED
        _wape_curve(T, sd, expt, thr),  # direct PWBA
        _wape_curve(T, sx, expt, thr),  # Born-Ochkur
    )


def _save_plot(key, study, xs, xlabel, gosbed, direct=None, ochkur=None, logx=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(xs, gosbed, "o-", color="#08519c", lw=2, label="GOS-BED WAPE")
    if direct is not None:
        ax.plot(xs, direct, "s--", color="#c6dbef", lw=1.3, label="direct PWBA WAPE")
    if ochkur is not None:
        ax.plot(xs, ochkur, "^-.", color="#6baed6", lw=1.3, label="Ochkur WAPE")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("WAPE vs experiment (%)")
    ax.set_title(f"{study} convergence: {key}")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    p = os.path.join(OUT_DIR, f"{study}_{key}.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def _save_csv(key, study, header, rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, f"{study}_{key}.csv")
    with open(p, "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(
                ",".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in r)
                + "\n"
            )
    return p


# ----------------------------- accuracy levers -----------------------------


def sweep_scalar(key, study, param, values, born_too=False, logx=False):
    """Generic single-parameter sweep that re-runs the GOS pipeline per value and records
    the GOS-BED WAPE (and optionally the Born-intermediate WAPEs). `param` is the
    gos_born_cross_section keyword to vary."""
    print(f"[{study}] {key}: sweeping {param} over {list(values)}", flush=True)
    gb, dr, ox, rows = [], [], [], []
    for v in values:
        print(f"  {param}={v} ...", flush=True)
        T, sd, sx, sb, thr = _run(key, **{param: v})
        wgb, wd, wx = _wapes(key, T, sd, sx, sb, thr)
        peak = float(np.max(sb))
        gb.append(wgb)
        dr.append(wd)
        ox.append(wx)
        rows.append((v, peak, wgb, wd, wx))
        print(
            f"    GOS-BED peak {peak:.3f}  WAPE {wgb:.1f}%"
            + (f"  (PWBA {wd:.1f}%, Ochkur {wx:.1f}%)" if born_too else "")
        )
    csv = _save_csv(
        key, study, f"{param},gosbed_peak,gosbed_wape,pwba_wape,ochkur_wape", rows
    )
    png = _save_plot(
        key,
        study,
        list(values),
        param,
        gb,
        direct=dr if born_too else None,
        ochkur=ox if born_too else None,
        logx=logx,
    )
    _plateau(study, list(values), gb)
    print(f"  -> {csv}\n  -> {png}")


def sweep_xc(key, values):
    """HF/TDHF vs functional/TDDFT correlated dipole. None means HF; a string is an xc
    functional. With a functional the HOMO energy is a poor IP, so delta_scf is used."""
    print(f"[xc] {key}: {values}", flush=True)
    rows, labels, gb = [], [], []
    for xc in values:
        xc_val = None if xc in ("None", "none", None) else xc
        ipm = GOS_IP_METHOD if xc_val is None else "delta_scf"
        print(f"  xc={xc_val} (ip={ipm}) ...", flush=True)
        T, sd, sx, sb, thr = _run(key, xc=xc_val, ip_method=ipm)
        wgb, _, _ = _wapes(key, T, sd, sx, sb, thr)
        peak = float(np.max(sb))
        rows.append((xc_val or "HF", peak, wgb))
        labels.append(xc_val or "HF")
        gb.append(wgb)
        print(f"    GOS-BED peak {peak:.3f}  WAPE {wgb:.1f}%")
    csv = _save_csv(key, "xc", "xc,gosbed_peak,gosbed_wape", rows)
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.bar(range(len(labels)), gb, color="#08519c")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("GOS-BED WAPE (%)")
    ax.set_title(f"correlated-dipole comparison: {key}")
    ax.grid(alpha=0.3, axis="y")
    os.makedirs(OUT_DIR, exist_ok=True)
    png = os.path.join(OUT_DIR, f"xc_{key}.png")
    fig.tight_layout()
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print(f"  -> {csv}\n  -> {png}")


def sweep_ip(key, lo=-2.0, hi=2.0, n=9):
    """Scan the HOMO binding by shifting the experimental/Koopmans first IP by lo..hi eV,
    mapping the S ~ 1/B^2 sensitivity. Reports WAPE vs the imposed first IP."""
    base = GOS_IP_EV.get(key)
    if base is None:  # anchor the scan on the Koopmans IP from one reference run
        T, sd, sx, sb, thr = _run(key)
        base = thr
    shifts = np.linspace(lo, hi, n)
    print(f"[ip] {key}: scanning first IP = {base:.2f} eV + [{lo},{hi}] eV", flush=True)
    gb, rows = [], []
    for ds in shifts:
        ip = base + ds
        print(f"  IP={ip:.2f} eV ...", flush=True)
        T, sd, sx, sb, thr = _run(key, ip_eV=ip)
        wgb, _, _ = _wapes(key, T, sd, sx, sb, thr)
        gb.append(wgb)
        rows.append((ip, float(np.max(sb)), wgb))
        print(f"    GOS-BED peak {np.max(sb):.3f}  WAPE {wgb:.1f}%")
    csv = _save_csv(key, "ip", "first_ip_eV,gosbed_peak,gosbed_wape", rows)
    png = _save_plot(key, "ip", [r[0] for r in rows], "imposed first IP (eV)", gb)
    imin = int(np.argmin(gb))
    print(
        f"  minimum WAPE {gb[imin]:.1f}% at IP {rows[imin][0]:.2f} eV "
        f"(Koopmans/expt base {base:.2f} eV)"
    )
    print(f"  -> {csv}\n  -> {png}")


# ----------------------------- convergence checks -----------------------------


def sweep_dipole_sum(key, values=(2, 3, 4, 5, 6)):
    """Track captured channel dipole strength as diffuse functions are added.

    A plateau suggests convergence; continued growth warns of unstable or spurious continuum strength.
    """
    spec = _spec(key)
    T = np.array(
        [100.0]
    )  # a single energy is enough; we only need the dipole structure
    ns = [int(v) for v in values]
    print(f"[dipole-sum] {key}: per-channel captured Ni vs n_diffuse {ns}", flush=True)
    per_n = []  # per_n[k] = list of channel dicts at n_diffuse=ns[k]
    tdas = []  # whether each point fell back to TDA (not comparable to full-RPA points)
    for n in ns:
        print(f"  n_diffuse={n} ...", flush=True)
        _, _, _, _, info = _run_info(key, spec, T, n_diffuse=n)
        chans = info["channel_dipole"] or []
        chans = sorted(chans, key=lambda c: c["B_eV"])  # by binding, tightest first
        tot = sum(c["dipole_sum"] for c in chans)
        cov = sum(c["covered"] for c in chans)
        tda = bool(info.get("tda_fallback", False))
        per_n.append(chans)
        tdas.append(tda)
        print(
            f"    {len(chans)} channels, {cov} covered; total captured dipole sum Ni = {tot:.3f}"
            + ("  [TDA fallback -- not comparable]" if tda else "")
        )
    _dipole_outputs(key, ns, per_n, tdas)


def _run_info(key, spec, T, **overrides):
    """Like _run but also returns the info dict (for channel_dipole)."""
    kw = dict(
        basis=GOS_BASIS,
        n_diffuse=GOS_NDIFFUSE,
        sphere_L=GOS_SPHERE_L,
        ip_method=GOS_IP_METHOD,
        ip_eV=GOS_IP_EV.get(key),
        xc=GOS_XC,
        nstates=GOS_NSTATES,
        spin=spec["kw"].get("spin"),
        exchange="all",
        verbose=True,
    )
    kw.update(overrides)
    (sd, sx, sb), info = gos_born_cross_section(spec["smiles"], T, **kw)
    return T, sd, sx, sb, info


def _dipole_outputs(key, ns, per_n, tdas):
    os.makedirs(OUT_DIR, exist_ok=True)
    # CSV: one row per (n_diffuse, channel index), with binding, captured Ni, and the TDA flag
    p = os.path.join(OUT_DIR, f"dipolesum_{key}.csv")
    with open(p, "w") as f:
        f.write(
            "n_diffuse,tda,channel,B_eV,N_occ,dipole_sum,n_states,w_max,covered,total_dipole\n"
        )
        for n, chans, tda in zip(ns, per_n, tdas):
            tot = sum(c["dipole_sum"] for c in chans)
            for j, c in enumerate(chans):
                f.write(
                    f"{n},{int(tda)},{j},{c['B_eV']:.3f},{c['N_occ']:.0f},"
                    f"{c['dipole_sum']:.5f},{c['n_states']},{c['w_max']:.3f},"
                    f"{int(c['covered'])},{tot:.5f}\n"
                )
    # plot: total + the largest channels; TDA points drawn hollow (not comparable to RPA)
    totals = [sum(c["dipole_sum"] for c in chans) for chans in per_n]
    last = per_n[-1]
    top = sorted(range(len(last)), key=lambda j: last[j]["dipole_sum"], reverse=True)[
        :4
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(ns, totals, "-", color="#08519c", lw=2.4, zorder=1)
    for n, tot, tda in zip(ns, totals, tdas):  # solid = full RPA, hollow = TDA fallback
        ax.plot(
            [n],
            [tot],
            "o",
            ms=8,
            color="#08519c",
            mfc=("white" if tda else "#08519c"),
            zorder=2,
        )
    ax.plot([], [], "o", color="#08519c", label="total $\\sum_i N_i$ (full RPA)")
    ax.plot(
        [], [], "o", color="#08519c", mfc="white", label="TDA fallback (not comparable)"
    )
    for j in top:
        ser = [chans[j]["dipole_sum"] if j < len(chans) else np.nan for chans in per_n]
        ax.plot(ns, ser, "s--", lw=1.2, label=f"channel B={last[j]['B_eV']:.1f} eV")
    ax.set_xlabel("n_diffuse")
    ax.set_ylabel("captured dipole sum $N_i$")
    ax.set_title(f"dipole-sum convergence: {key}")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    png = os.path.join(OUT_DIR, f"dipolesum_{key}.png")
    fig.savefig(png, dpi=140)
    plt.close(fig)
    # Use full-RPA points for the verdict -- a TDA point changes the response (drops the Y block),
    # not the basis, so it is not comparable to the RPA points and must be excluded.
    rpa = [(n, tot) for n, tot, t in zip(ns, totals, tdas) if not t]
    if len(rpa) >= 3:
        rns, rtot = [r[0] for r in rpa], [r[1] for r in rpa]
        d1, d2 = abs(rtot[-1] - rtot[-2]), abs(rtot[-2] - rtot[-3])
        slope = rtot[-1] - rtot[0]
        if d1 < 0.05 and d2 < 0.08:
            verdict = "converged (dipole stable; GOS-BED trustworthy)"
        else:
            direction = "rising" if slope > 0 else "falling"
            verdict = (
                f"not converged: {direction} {slope:+.2f} across full-RPA points "
                f"n={rns[0]}..{rns[-1]} -> dipole is basis-soft, report a band"
            )
        print(
            f"  total captured dipole (full RPA only): {rtot[0]:.3f} -> {rtot[-1]:.3f}  "
            f"[{verdict}]"
        )
    else:
        print("  too few full-RPA points for a verdict (most fell back to TDA)")
    tda_ns = [n for n, t in zip(ns, tdas) if t]
    if tda_ns:
        print(
            f"  note: n_diffuse={tda_ns} used the TDA fallback, excluded from the verdict"
        )
    print(f"  -> {p}\n  -> {png}")


def sum_rule(key):
    """Bethe f-sum sum_n f_n(K) -> N_e vs K: the basis momentum reach. A fast falloff means
    large-K (close-collision) GOS strength is missing from the Gaussian basis."""
    spec = _spec(key)
    Kmags = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    print(f"[sumrule] {key}: Bethe f-sum vs K", flush=True)
    res = validate_bethe_sum_mol(
        smiles=spec["smiles"], basis=GOS_BASIS, n_diffuse=GOS_NDIFFUSE, Kmags=Kmags
    )
    # validate_bethe_sum_mol prints; if it returns (K, sum/N) use it, else re-read its print.
    if isinstance(res, (list, tuple, np.ndarray)) and len(res) == 2:
        Ks, ratio = np.asarray(res[0], float), np.asarray(res[1], float)
        rows = list(zip(Ks.tolist(), ratio.tolist()))
        csv = _save_csv(
            key, "sumrule", "K,sum_over_N", [(float(k), float(r)) for k, r in rows]
        )
        fig, ax = plt.subplots(figsize=(7, 4.4))
        ax.plot(Ks, ratio, "o-", color="#08519c", lw=2)
        ax.axhline(1.0, color="0.6", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("momentum transfer K (a.u.)")
        ax.set_ylabel(r"$\sum_n f_n(K)\,/\,N_e$")
        ax.set_title(f"Bethe sum-rule reach: {key}")
        ax.grid(alpha=0.3)
        os.makedirs(OUT_DIR, exist_ok=True)
        png = os.path.join(OUT_DIR, f"sumrule_{key}.png")
        fig.tight_layout()
        fig.savefig(png, dpi=140)
        plt.close(fig)
        print(f"  -> {csv}\n  -> {png}")
    else:
        print(
            "  (validate_bethe_sum_mol printed the sum/N table above; "
            "no array returned to plot)"
        )


def _plateau(study, xs, ys):
    """Report whether the metric has plateaued: max step over the last two intervals."""
    if len(ys) < 3:
        return
    last = abs(ys[-1] - ys[-2])
    prev = abs(ys[-2] - ys[-3])
    flat = last < 0.3 and prev < 0.5  # WAPE percentage points
    tail = f"{ys[-3]:.1f} -> {ys[-2]:.1f} -> {ys[-1]:.1f}"
    print(
        f"  plateau check [{study}]: last steps {tail} %  "
        + ("(converged)" if flat else "(still changing -> extend the sweep)")
    )


STUDIES = {
    "ndiffuse": lambda key, vals: sweep_scalar(
        key, "ndiffuse", "n_diffuse", [int(v) for v in (vals or (2, 3, 4, 5, 6))]
    ),
    "beta": lambda key, vals: sweep_scalar(
        key, "beta", "diffuse_beta", [float(v) for v in (vals or (2.5, 3.0, 3.5))]
    ),
    "sphere": lambda key, vals: sweep_scalar(
        key,
        "sphere",
        "sphere_L",
        [int(v) for v in (vals or (4, 6, 8, 10))],
        born_too=True,
    ),
    "nk": lambda key, vals: sweep_scalar(
        key,
        "nk",
        "nK",
        [int(v) for v in (vals or (80, 160, 320))],
        born_too=True,
        logx=True,
    ),
    "xc": lambda key, vals: sweep_xc(key, vals or (None, "camb3lyp")),
    "ip": lambda key, vals: sweep_ip(key),
    "sumrule": lambda key, vals: sum_rule(key),
    "dipole-sum": lambda key, vals: sweep_dipole_sum(
        key, [int(v) for v in (vals or (2, 3, 4, 5, 6))]
    ),
}


def main():
    args = sys.argv[1:]
    if len(args) < 2 or args[0] not in STUDIES:
        sys.exit(
            "usage: python -m scripts.validation.convergence <study> <species> [values...]\n"
            f"  studies: {', '.join(STUDIES)}\n"
            f"  species: {', '.join(sorted(GOS_OK))}"
        )
    study, key = args[0], args[1]
    vals = tuple(args[2:]) if len(args) > 2 else None
    if key not in GOS_OK:
        sys.exit(
            f"{key}: not an all-electron GOS species; choose from {sorted(GOS_OK)}"
        )
    STUDIES[study](key, vals)


if __name__ == "__main__":
    main()
