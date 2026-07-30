"""Electron-impact excitation cross sections from molecular structure.

Dipole channels use BEf scaling; optional forbidden and triplet channels use separate first-order models. Cross sections are in A^2.
"""

from dataclasses import dataclass, field

import numpy as np

from physconst import HARTREE_EV as _HARTREE, A02_TO_A2 as _A02_TO_A2


# --- BEf-scaling: dipole-allowed channels ---
def _F(u):
    return (
        1.0 / (5.0 * (1.0 + u) ** 5)
        + 1.0 / (4.0 * (1.0 + u) ** 4)
        + 1.0 / (3.0 * (1.0 + u) ** 3)
        + 1.0 / (2.0 * (1.0 + u) ** 2)
        + 1.0 / (1.0 + u)
        - np.log((1.0 + u) / u)
    )


def _born_pwb(T_eV, W_eV, f0, B_eV):
    T = np.atleast_1d(np.asarray(T_eV, float)) / _HARTREE
    W = W_eV / _HARTREE
    B = B_eV / _HARTREE
    out = np.zeros_like(T)
    m = T > W
    if np.any(m):
        Tm = T[m]
        ko = np.sqrt(2.0 * Tm)
        kf = np.sqrt(2.0 * (Tm - W))
        alpha = np.sqrt(2.0 * B) + np.sqrt(2.0 * max(B - W, 1e-9))
        umin = ((ko - kf) / alpha) ** 2
        umax = ((ko + kf) / alpha) ** 2
        out[m] = (
            np.clip((2.0 * np.pi * f0 / (W * ko**2)) * (_F(umax) - _F(umin)), 0.0, None)
            * _A02_TO_A2
        )
    return out


def _bef(T_eV, W_eV, f0, B_eV):
    T = np.asarray(T_eV, float)
    return _born_pwb(T_eV, W_eV, f0, B_eV) * (T / (T + B_eV + W_eV))


# --- Ochkur-Rudge exchange: spin-forbidden triplet channels ---
def _m2_avg(mol, dm_ao_list, K_grid, n_dirs=26, chunk=150):
    from pyscf.gto import ft_ao

    # quasi-uniform directions on the sphere (Fibonacci lattice)
    i = np.arange(n_dirs, dtype=float)
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    z = 1.0 - 2.0 * (i + 0.5) / n_dirs
    rho = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    dirs = np.column_stack([rho * np.cos(phi), rho * np.sin(phi), z])

    Gv = (K_grid[:, None, None] * dirs[None, :, :]).reshape(-1, 3)  # (nK*n_dirs, 3)
    D = np.asarray(dm_ao_list)  # (n_states, nao, nao)
    out = np.empty((D.shape[0], Gv.shape[0]))
    for i0 in range(0, Gv.shape[0], chunk):
        ft = ft_ao.ft_aopair(mol, Gv[i0 : i0 + chunk])  # (g, nao, nao) complex
        out[:, i0 : i0 + chunk] = np.abs(np.einsum("gij,nij->ng", ft, D)) ** 2
    return out.reshape(D.shape[0], len(K_grid), n_dirs).mean(axis=2)


def _ochkur_rudge(T_eV, W_eV, B_eV, K_grid, m2K, exchange="rudge"):
    T = np.atleast_1d(np.asarray(T_eV, float)) / _HARTREE
    W = W_eV / _HARTREE
    B = max(B_eV, W_eV) / _HARTREE  # guard: B >= W for a bound excitation
    lnK = np.log(K_grid)
    out = np.zeros_like(T)
    m = T > W
    if not np.any(m):
        return out
    ki = np.sqrt(2.0 * T[m])
    kf = np.sqrt(2.0 * (T[m] - W))
    for j, (a, b) in enumerate(zip(ki, kf)):
        Kmin, Kmax = max(a - b, K_grid[0]), min(a + b, K_grid[-1])
        if Kmax <= Kmin:
            continue
        grid = np.linspace(np.log(Kmin), np.log(Kmax), 60)
        K = np.exp(grid)
        m2 = np.interp(grid, lnK, m2K)  # interp in log K
        integral = np.trapezoid(m2 * K * K, grid)  # Int |M|^2 K dK  (dK = K dlnK)
        den = (b * b + 2.0 * B) ** 2 if exchange == "rudge" else (a**4)
        out_m = 6.0 * np.pi / (a * a * den) * integral
        out[np.where(m)[0][j]] = out_m * _A02_TO_A2
    return out


def _born_gos(T_eV, W_eV, K_grid, m2K, B_eV=None, exchange=False):
    T = np.atleast_1d(np.asarray(T_eV, float)) / _HARTREE
    W = W_eV / _HARTREE
    B = (B_eV if B_eV else W_eV) / _HARTREE
    lnK = np.log(K_grid)
    out = np.zeros_like(T)
    m = T > W
    if not np.any(m):
        return out
    ki = np.sqrt(2.0 * T[m])
    kf = np.sqrt(2.0 * (T[m] - W))
    for j, (a, b) in enumerate(zip(ki, kf)):
        Kmin, Kmax = max(a - b, K_grid[0]), min(a + b, K_grid[-1])
        if Kmax <= Kmin:
            continue
        grid = np.linspace(np.log(Kmin), np.log(Kmax), 80)
        K = np.exp(grid)
        m2 = np.interp(grid, lnK, m2K)
        if exchange:  # x K for dK = K dlnK
            D = b * b + 2.0 * B
            w = 1.0 / (K * K) - 1.0 / D + (K * K) / (D * D)
        else:
            w = 1.0 / (K * K)
        integral = np.trapezoid(m2 * w, grid)  # Int |M|^2 [..] dK
        out[np.where(m)[0][j]] = 8.0 * np.pi / (a * a) * integral * _A02_TO_A2
    return out


def _boost(T_eV, W_eV, boost):
    if not boost:
        return 1.0
    A, s = boost
    x = np.asarray(T_eV, float) / W_eV
    g = 1.0 + A * np.exp(-(np.clip(x, 1.0, None) - 1.0) / s)
    return np.where(x > 1.0, g, 1.0)


def _fc_samples(W_eV, width, n=7):
    if not width or width <= 0:
        return np.array([W_eV]), np.array([1.0])
    lo = max(W_eV - 1.5 * width, 0.3 * W_eV)
    hi = W_eV + 2.0 * width
    Wk = np.linspace(lo, hi, n)
    wt = np.exp(-0.5 * ((Wk - W_eV) / width) ** 2)
    return Wk, wt / wt.sum()


# --- State mapping and channel bookkeeping ---
def degenerate_groups(Ws, tol=0.01, Bs=None, b_tol=0.2):
    """Group indices of degenerate roots (sorted by energy); tol is tight so distinct near-
    degenerate states stay separate. With hole energies `Bs`, roots within tol merge only if
    their holes agree within b_tol eV. Compared against the first group member."""
    order = sorted(range(len(Ws)), key=lambda i: Ws[i])
    groups = []
    for i in order:
        if groups:
            j = groups[-1][0]
            close = abs(Ws[i] - Ws[j]) < tol
            same_hole = True
            if Bs is not None and Bs[i] and Bs[j]:
                same_hole = abs(Bs[i] - Bs[j]) < b_tol
            if close and same_hole:
                groups[-1].append(i)
                continue
        groups.append([i])
    return groups


def assign_optimal(cost_rows, n_cand, unmatched_cost, big=1e9):
    """Assign each row to at most one candidate using the Hungarian algorithm."""
    n_ref = len(cost_rows)
    if n_ref == 0:
        return []
    from scipy.optimize import linear_sum_assignment

    C = np.full((n_ref, n_cand + n_ref), big)
    for i, row in enumerate(cost_rows):
        for j, cost in enumerate(row):
            if cost is not None:
                C[i, j] = cost
        C[i, n_cand + i] = unmatched_cost
    rows, cols = linear_sum_assignment(C)
    assignment = [None] * n_ref
    for i, j in zip(rows, cols):
        if j < n_cand and C[i, j] < big:
            assignment[i] = int(j)
    return assignment


def _override_symmetry(state):
    if not state:
        return None, None
    for term in ("Pi", "Delta", "Phi"):
        if term in state:
            return 2, "perpendicular"
    if "Sigma" in state:
        return 1, "parallel"
    return None, None


def _group_polarization(dipoles, indices, axis):
    if not dipoles:
        return None
    axis = np.asarray(axis, float)
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("f-override polarization axis must be nonzero")
    axis = axis / norm
    parallel = total = 0.0
    for index in indices:
        if index >= len(dipoles) or dipoles[index] is None:
            return None
        dipole = np.asarray(dipoles[index], float).ravel()[:3]
        parallel += float(np.dot(dipole, axis)) ** 2
        total += float(np.dot(dipole, dipole))
    return None if total < 1e-12 else parallel / total


def _apply_f_override(
    channels,
    overrides,
    verbose,
    dW_max=1.2,
    unmatched_cost=1.5,
    shift_W=True,
    dipoles=None,
    axis=(0.0, 0.0, 1.0),
    w_sym=0.3,
    w_pol=0.5,
):
    raw = (
        list(overrides.items())
        if isinstance(overrides, dict)
        else [tuple(o) for o in overrides]
    )
    ov = [
        (float(item[0]), float(item[1]), item[2] if len(item) >= 3 else None)
        for item in raw
    ]
    if not ov or not channels:
        return channels
    Ws = [c[0] for c in channels]
    Bs = [c[2] for c in channels]
    groups = degenerate_groups(Ws, Bs=Bs)  # index lists into `channels`
    gW = [float(np.mean([Ws[i] for i in g])) for g in groups]
    gF = [float(sum(channels[i][1] for i in g)) for g in groups]

    def _cost(o, j):
        dW = abs(gW[j] - o[0])
        if dW > dW_max or gF[j] <= 0 or o[1] <= 0:
            return None
        cost = dW + 2.0 * abs(np.log10(gF[j] / o[1]))
        expected, polarization = _override_symmetry(o[2])
        if expected is not None:
            cost += w_sym * (len(groups[j]) != expected)
            cos2 = _group_polarization(dipoles, groups[j], axis)
            if cos2 is not None:
                mismatch = 1.0 - cos2 if polarization == "parallel" else cos2
                cost += w_pol * mismatch
        return cost

    rows = [[_cost(o, j) for j in range(len(groups))] for o in ov]
    best_asn = assign_optimal(rows, len(groups), unmatched_cost)

    out = list(channels)
    for (Wr, facc, state), j in zip(ov, best_asn):
        if j is None:
            if verbose:
                state_tag = f" {state}" if state else ""
                print(
                    f"    f-override{state_tag} {Wr:.2f} eV (f={facc:.3f}): "
                    "no matching channel, skipped"
                )
            continue
        Wg, fg, idx = gW[j], gF[j], groups[j]
        for i in idx:
            W, f, B = out[i]
            out[i] = ((Wr if shift_W else W), f * facc / fg, B)
        if verbose:
            tag = f", W {Wg:.2f} -> {Wr:.2f} eV" if shift_W else ""
            print(f"    f-override: {Wg:.2f} eV group f {fg:.3f} -> {facc:.3f}{tag}")
    return out


def _converged_mask(td, n):
    conv = getattr(td, "converged", None)
    if conv is None:
        return np.ones(n, bool)
    conv = np.atleast_1d(np.asarray(conv, bool))
    if conv.size == 1:
        return np.repeat(conv, n)
    out = np.ones(n, bool)
    out[: min(n, conv.size)] = conv[:n]
    return out


@dataclass
class ExcitationResult:
    """Cross-section result for one target. sigma is the dipole-allowed total (A^2 on T_eV);
    sigma_total adds the forbidden-singlet and triplet-exchange contributions."""

    smiles: str
    IP_eV: float
    transitions: list  # (W_eV, f0, B_eV) dipole-allowed channels used
    T_eV: np.ndarray = field(repr=False)
    sigma: np.ndarray = field(repr=False)  # dipole-allowed total, A^2
    channel_curves: list = field(
        default_factory=list, repr=False
    )  # sigma(T) per transition
    triplets: list = field(
        default_factory=list
    )  # dicts: W_eV, B_eV, sigma (A^2 on T_eV)
    sigma_triplet: np.ndarray = field(default=None, repr=False)
    forbidden: list = field(
        default_factory=list
    )  # dipole-forbidden singlets (same dicts)
    sigma_forbidden: np.ndarray = field(default=None, repr=False)
    dipoles: list = field(
        default_factory=list, repr=False
    )  # transition dipole vectors,
    #   a.u., parallel to `transitions`; used by the state mapping to score channel
    #   polarization (Sigma vs Pi). Empty if unavailable.

    @property
    def n_channels(self):
        return len(self.transitions)

    @property
    def sigma_total(self):
        """Dipole-allowed + dipole-forbidden + triplet-exchange total (A^2)."""
        tot = self.sigma
        if self.sigma_forbidden is not None:
            tot = tot + self.sigma_forbidden
        if self.sigma_triplet is not None:
            tot = tot + self.sigma_triplet
        return tot


# --- Electronic structure (pyscf) ---
def _hole_energies(mf, td, spin0):
    out = []
    for xy in td.xy:
        X = xy[0]
        if spin0 == 0:
            w = np.sum(np.asarray(X) ** 2, axis=1)  # (nocc,)
            occ_e = mf.mo_energy[mf.mo_occ > 0]
            out.append(-float(occ_e[np.argmax(w)]) * _HARTREE)
        else:
            best = None
            for s, Xs in enumerate(X):  # (Xa, Xb)
                Xs = np.asarray(Xs)
                if Xs.size == 0:
                    continue
                w = np.sum(Xs**2, axis=1)
                occ_e = mf.mo_energy[s][mf.mo_occ[s] > 0]
                cand = (float(np.max(w)), -float(occ_e[np.argmax(w)]) * _HARTREE)
                if best is None or cand[0] > best[0]:
                    best = cand
            out.append(best[1] if best else None)
    return out


def _dipole_dms(mf, td, spin0, indices):
    dms = []
    if spin0 == 0:
        C = mf.mo_coeff
        occ, vir = mf.mo_occ > 0, mf.mo_occ == 0
        for i in indices:
            X, Y = td.xy[i]
            t = np.asarray(X)
            if Y is not None and np.ndim(Y):
                t = t + np.asarray(Y)
            dms.append(np.sqrt(2.0) * (C[:, occ] @ t @ C[:, vir].T))
    else:
        for i in indices:
            X, Y = td.xy[i]
            dm = 0.0
            for s in (0, 1):
                Xs = np.asarray(X[s])
                if Xs.size == 0:
                    continue
                t = Xs
                if Y is not None and np.ndim(Y[s]) and np.asarray(Y[s]).size:
                    t = t + np.asarray(Y[s])
                C = mf.mo_coeff[s]
                occ, vir = mf.mo_occ[s] > 0, mf.mo_occ[s] == 0
                dm = dm + C[:, occ] @ t @ C[:, vir].T
            dms.append(dm)
    return dms


def _triplet_channels(
    mf,
    mol,
    IP_eV,
    T_eV,
    nstates,
    exchange,
    verbose,
    method="tda",
    w_min=2.0,
    boost=None,
):
    from pyscf import tdscf

    td = tdscf.TDA(mf) if method == "tda" else tdscf.TDDFT(mf)
    td.nstates = nstates
    td.singlet = False
    td.max_cycle = 200  # give stubborn Davidson roots a fair chance
    td.kernel()
    W = np.asarray(td.e, float) * _HARTREE
    B = _hole_energies(mf, td, 0)
    conv = _converged_mask(td, len(W))
    if verbose and not conv.all():
        print(f"    triplets: dropped {int((~conv).sum())} unconverged TD-SCF roots")
    keep = [(i, w) for i, w in enumerate(W) if conv[i] and w_min < w < IP_eV]
    if not keep:
        return []
    C = mf.mo_coeff
    occ, vir = mf.mo_occ > 0, mf.mo_occ == 0
    dms = []
    for i, _ in keep:
        X, Y = td.xy[i]
        t = np.asarray(X)
        if Y is not None and np.ndim(Y):
            t = t + np.asarray(Y)
        dms.append(C[:, occ] @ t @ C[:, vir].T)  # AO transition density (no spin sqrt2)
    K_grid = np.logspace(-2, np.log10(60.0), 70)
    m2 = _m2_avg(mol, dms, K_grid)
    chans = []
    for (i, w), m2K in zip(keep, m2):
        b = B[i] if B[i] and B[i] > 0 else IP_eV
        # gate the boost to low-threshold triplets (w < 8 eV): it is calibrated on the a3Pi
        # deficit (~6 eV) and OVER-corrects higher triplets (CO b3Sigma+ at 10.4 eV blew up
        # to ~360% WAPE when boosted species-wide).
        sig = _ochkur_rudge(T_eV, w, b, K_grid, m2K, exchange=exchange) * (
            _boost(T_eV, w, boost) if w < 8.0 else 1.0
        )
        if sig.max() > 1e-6:
            chans.append(dict(W_eV=float(w), B_eV=float(b), sigma=sig))
    if verbose:
        pk = max((c["sigma"].max() for c in chans), default=0.0)
        print(
            f"    triplets: {len(chans)} sub-IP channels, strongest peak {pk:.3f} A^2"
        )
    return chans


def _augment_basis(atoms, basis, n_diffuse, beta=2.5):
    if not n_diffuse:
        return basis
    from pyscf import gto

    out = {}
    for sym in {s for s, _ in atoms}:
        base = [list(b) for b in gto.basis.load(basis, sym)]
        for l in (0, 1):
            expts = [
                prim[0]
                for b in base
                if b[0] == l
                for prim in b[1:]
                if isinstance(prim, (list, tuple))
            ]
            if not expts:
                continue
            e = min(expts)
            for _ in range(n_diffuse):
                e = e / beta
                base.append([l, [e, 1.0]])
        out[sym] = base
    return out


def _optimize_geometry(atoms, charge, spin, xc, basis, ecp, verbose):
    from pyscf import dft, gto
    from pyscf.geomopt.geometric_solver import optimize as _geomopt

    ne = sum(gto.charge(sym) for sym, _ in atoms) - charge
    s = spin if spin is not None else ne % 2
    mol = gto.M(
        atom=atoms,
        basis=basis,
        charge=charge,
        spin=s,
        **({"ecp": ecp} if ecp else {}),
    )
    mf = dft.RKS(mol) if s == 0 else dft.UKS(mol)
    mf.xc = xc
    mol_opt = _geomopt(mf, maxsteps=60)
    out = [
        (mol_opt.atom_symbol(i), tuple(mol_opt.atom_coord(i) * 0.52917721092))
        for i in range(mol_opt.natm)
    ]
    if verbose:
        print(f"    geometry: MMFF guess refined at {xc}/{basis} (geomeTRIC)")
    return out


def _electronic_structure(
    smiles,
    basis,
    xc,
    nstates,
    spin,
    ip_ev,
    ecp,
    verbose,
    atoms=None,
    geom="mmff",
    geom_xc="b3lyp",
    geom_basis="def2-svp",
    n_diffuse=0,
):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from pyscf import gto, dft, tdscf

    m0 = Chem.MolFromSmiles(smiles)
    if m0 is None:
        raise ValueError(f"could not parse SMILES {smiles!r}")
    q = Chem.GetFormalCharge(m0)
    m = Chem.AddHs(m0)
    if atoms is None:
        if AllChem.EmbedMolecule(m, randomSeed=1) != 0:
            raise ValueError("could not generate a 3D geometry for this SMILES")
        AllChem.MMFFOptimizeMolecule(m)
        atoms = [
            (a.GetSymbol(), tuple(m.GetConformer().GetAtomPosition(i)))
            for i, a in enumerate(m.GetAtoms())
        ]
        if geom == "opt" and len(atoms) > 1:
            # MMFF is a starting guess only -- it stretches cumulated/multiply-bonded
            # triatomics (N2O, CO2) by ~0.25 A. A cheap KS optimisation fixes this ab initio.
            atoms = _optimize_geometry(
                atoms, q, spin, geom_xc, geom_basis, ecp, verbose
            )
    nelec = sum(a.GetAtomicNum() for a in m.GetAtoms()) - q
    if not isinstance(xc, str):
        raise TypeError("xc must name one density functional")

    basis_aug = _augment_basis(atoms, basis, n_diffuse)

    def _ground(charge, forced=None):
        ne = nelec - (charge - q)
        state_spin = ne % 2 if forced is None else forced
        mol = gto.M(
            atom=atoms,
            basis=basis_aug,
            charge=charge,
            spin=state_spin,
            **({"ecp": ecp} if ecp else {}),
        )
        mf = dft.RKS(mol) if state_spin == 0 else dft.UKS(mol)
        mf.xc = xc
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"SCF did not converge for charge {charge}")
        return mf, state_spin

    mf, spin0 = _ground(q, forced=spin)
    if ip_ev is not None:
        IP, ip_src = float(ip_ev), "given"
    else:
        mf_cat, _ = _ground(q + 1)
        IP, ip_src = (mf_cat.e_tot - mf.e_tot) * _HARTREE, "dSCF"
    if IP <= 0:
        raise ValueError(f"computed ionization energy is not positive: {IP:.3f} eV")

    td = tdscf.TDDFT(mf)
    td.nstates = nstates
    td.max_cycle = 200  # give stubborn Davidson roots a fair chance
    td.kernel()
    W = np.asarray(td.e, float) * _HARTREE
    f = np.asarray(td.oscillator_strength(), float)
    B = _hole_energies(mf, td, spin0)
    if verbose:
        nbad = int((~_converged_mask(td, len(W))).sum())
        print(
            f"  {smiles}: IP({ip_src})={IP:.2f} eV, {nstates} TDDFT states, "
            f"{int(np.sum((f > 1e-3) & (W < IP)))} dipole-allowed sub-IP channels"
            + (f" ({nbad} roots unconverged -> excluded)" if nbad else "")
        )
    return W, f, B, IP, mf, mf.mol, spin0, td


# --- Driver ---
def solve(
    smiles,
    T_eV,
    basis="aug-cc-pvtz",
    xc="camb3lyp",
    nstates=20,
    spin=None,
    ip_ev=None,
    ecp=None,
    f_min=1e-3,
    b_mode="orbital",
    include_triplets=False,
    exchange="rudge",
    triplet_method="tda",
    triplet_wmin=2.0,
    atoms=None,
    f_override=None,
    override_W=True,
    f_override_dw=1.2,
    f_override_cost=1.5,
    born="gos",
    triplet_boost=None,
    fc_width=0.0,
    singlet_exchange=False,
    include_forbidden=False,
    geom="mmff",
    geom_xc="b3lyp",
    geom_basis="def2-svp",
    n_diffuse=0,
    verbose=True,
):
    """Calculate molecular excitation cross sections on ``T_eV``.

    Options select the binding-energy denominator, Born treatment, and optional forbidden or triplet channels. Returns cross sections in A^2.
    """
    W, f, B, IP, mf, mol, spin0, td = _electronic_structure(
        smiles,
        basis,
        xc,
        nstates,
        spin,
        ip_ev,
        ecp,
        verbose,
        atoms=atoms,
        geom=geom,
        geom_xc=geom_xc,
        geom_basis=geom_basis,
        n_diffuse=n_diffuse,
    )
    T = np.asarray(T_eV, float)
    conv = _converged_mask(td, len(W))  # drop unconverged Davidson roots
    cand, roots = [], []
    for i, (Wn, fn, Bn) in enumerate(zip(W, f, B)):
        if conv[i] and fn > f_min and 0.0 < Wn < IP:  # dipole-allowed, bound-bound
            Bch = IP if b_mode == "ip" or not Bn or Bn < Wn else Bn
            cand.append((float(Wn), float(fn), float(Bch)))
            roots.append(i)
    f_raw = [c[1] for c in cand]
    tdip = np.asarray(td.transition_dipole())
    dipoles = [np.asarray(tdip[i], float) for i in roots]
    if f_override:  # rescale to accurate f0 and (optionally) shift W to the
        cand = _apply_f_override(
            cand,
            f_override,
            verbose,  # experimental threshold
            dW_max=f_override_dw,
            unmatched_cost=f_override_cost,
            shift_W=override_W,
            dipoles=dipoles,
        )

    forb = []
    curves = []
    norm_factors = []
    if born == "gos" and cand:
        dms = _dipole_dms(mf, td, spin0, roots)
        K_grid = np.logspace(-2, np.log10(60.0), 70)
        m2 = _m2_avg(mol, dms, K_grid)
        for (Wn, fn, Bn), f0, m2K in zip(cand, f_raw, m2):
            # normalise |M(K)|^2 so its K->0 limit reproduces the TDDFT f (GOS convention)
            F0 = 2.0 * (Wn / _HARTREE) * m2K[0] / K_grid[0] ** 2
            norm = (f0 / F0) if F0 > 0 else 1.0
            norm_factors.append(norm)
            scale = fn / f0 if f0 > 0 else 1.0  # lit-f rescale carried onto |M|^2
            m2s = m2K * (norm * scale)
            Wk, wt = _fc_samples(Wn, fc_width)  # Franck-Condon threshold envelope
            cur = 0.0
            for Wp, w in zip(Wk, wt):
                bornx = _born_gos(
                    T_eV, Wp, K_grid, m2s, B_eV=Bn, exchange=singlet_exchange
                )
                cur = cur + w * bornx * (T / (T + Bn + Wp))  # BE scaling
            curves.append(cur)
        if include_forbidden:
            # dipole-forbidden singlets (f~0, finite |M(K)|^2): borrow the median allowed-
            # channel normalisation since the K->0 f-limit can't fix the convention here
            forb_roots = [
                i
                for i, (Wn, fn) in enumerate(zip(W, f))
                if conv[i] and fn <= f_min and 0.0 < Wn < IP and i not in roots
            ]
            if forb_roots:
                conv = (
                    float(np.median(norm_factors))
                    if norm_factors
                    else (2.0 if spin0 == 0 else 1.0)
                )
                dms_f = _dipole_dms(mf, td, spin0, forb_roots)
                m2f = _m2_avg(mol, dms_f, K_grid)
                for i, m2K in zip(forb_roots, m2f):
                    Wn = float(W[i])
                    Bn = float(IP if b_mode == "ip" or not B[i] or B[i] < Wn else B[i])
                    sig = _born_gos(
                        T_eV, Wn, K_grid, m2K * conv, B_eV=Bn, exchange=singlet_exchange
                    ) * (T / (T + Bn + Wn))
                    if sig.max() > 1e-5:
                        forb.append(dict(W_eV=Wn, B_eV=Bn, sigma=sig))
                if verbose and forb:
                    pk = max(c["sigma"].max() for c in forb)
                    print(
                        f"    forbidden singlets: {len(forb)} sub-IP channels, "
                        f"strongest peak {pk:.3f} A^2"
                    )
    else:
        for Wn, fn, Bn in cand:
            Wk, wt = _fc_samples(Wn, fc_width)
            curves.append(
                np.sum([w * _bef(T_eV, Wp, fn, Bn) for Wp, w in zip(Wk, wt)], axis=0)
            )
    sigma = np.sum(curves, axis=0) if curves else np.zeros_like(T)
    used = [tuple(c) for c in cand]

    trip, sig_t = [], None
    if include_triplets:
        if spin0 == 0:
            trip = _triplet_channels(
                mf,
                mol,
                IP,
                T,
                nstates,
                exchange=exchange,
                verbose=verbose,
                method=triplet_method,
                w_min=triplet_wmin,
                boost=triplet_boost,
            )
            sig_t = (
                np.sum([c["sigma"] for c in trip], axis=0) if trip else np.zeros_like(T)
            )
        elif verbose:
            print("    (triplets skipped: open-shell reference)")
    sig_f = (
        np.sum([c["sigma"] for c in forb], axis=0)
        if forb
        else (np.zeros_like(T) if include_forbidden else None)
    )
    res = ExcitationResult(
        smiles=smiles,
        IP_eV=IP,
        transitions=used,
        T_eV=T,
        sigma=sigma,
        channel_curves=curves,
        triplets=trip,
        sigma_triplet=sig_t,
        forbidden=forb,
        sigma_forbidden=sig_f,
        dipoles=dipoles,
    )
    if verbose:
        pk = sigma.max() if sigma.size else 0.0
        print(
            f"    summed {len(used)} dipole channels -> peak sigma {pk:.3f} A^2 "
            f"@ {T[int(np.argmax(sigma))]:.0f} eV"
        )
    return res


# --- Outputs ---
def save_csv(res, path=None):
    """Write T_eV, totals, and per-channel sigma to CSV. Returns the path."""
    path = path or f"{_safe(res.smiles)}_excitation.csv"
    cols = [res.T_eV, res.sigma]
    names = ["T_eV", "sigma_dipole_A2"]
    if res.sigma_forbidden is not None:
        cols.append(res.sigma_forbidden)
        names.append("sigma_forbidden_A2")
    if res.sigma_triplet is not None:
        cols.append(res.sigma_triplet)
        names.append("sigma_triplet_A2")
    if res.sigma_triplet is not None or res.sigma_forbidden is not None:
        cols.append(res.sigma_total)
        names.append("sigma_total_A2")
    for i, (W, f, B) in enumerate(res.transitions):
        cols.append(res.channel_curves[i])
        names.append(f"ch{i+1}_{W:.2f}eV_f{f:.3f}")
    for i, c in enumerate(res.forbidden):
        cols.append(c["sigma"])
        names.append(f"x{i+1}_{c['W_eV']:.2f}eV")
    for i, c in enumerate(res.triplets):
        cols.append(c["sigma"])
        names.append(f"t{i+1}_{c['W_eV']:.2f}eV")
    np.savetxt(
        path, np.column_stack(cols), delimiter=",", header=",".join(names), comments=""
    )
    return path


def _group_pairs(pairs, tol=0.01):
    out = []
    for W, c in sorted(pairs, key=lambda p: p[0]):
        if out and abs(W - out[-1][0]) < tol:
            out[-1] = (out[-1][0], out[-1][1] + c)
        else:
            out.append((W, np.array(c)))
    return out


def plot_cross_section(
    res,
    path=None,
    expt=None,
    expt_label="evaluated data (dipole-allowed sum)",
    label_frac=0.08,
    max_labels=8,
):
    """Plot total and per-channel excitation curves and return the output path.

    Weak channels are drawn without individual legend entries.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = path or f"{_safe(res.smiles)}_excitation.png"
    fig, ax = plt.subplots(figsize=(8.2, 5.4))

    # merge degenerate components, then split into labelled (strong) and grey (weak)
    dip = _group_pairs(
        [(W, c) for (W, f, B), c in zip(res.transitions, res.channel_curves)]
    )
    tri = _group_pairs([(c["W_eV"], c["sigma"]) for c in res.triplets])
    fbd = _group_pairs([(c["W_eV"], c["sigma"]) for c in res.forbidden])
    n_weak = 0
    for chans, ls, tag in (
        (dip, "-", ""),
        (fbd, "-.", " (forbidden)"),
        (tri, ":", " (triplet)"),
    ):
        if not chans:
            continue
        pk = max(c.max() for _, c in chans)
        strong = sorted(chans, key=lambda p: -p[1].max())[:max_labels]
        strong = {id(c) for _, c in strong if c.max() >= label_frac * pk}
        for W, c in chans:
            if id(c) in strong:
                ax.plot(res.T_eV, c, ls, lw=1.1, alpha=0.75, label=f"{W:.1f} eV{tag}")
            else:
                ax.plot(res.T_eV, c, ls, lw=0.7, alpha=0.35, color="0.55")
                n_weak += 1
    if n_weak:
        ax.plot([], [], "-", lw=0.7, color="0.55", label=f"(+{n_weak} weaker channels)")

    ax.plot(res.T_eV, res.sigma, "k-", lw=2.2, label="total dipole-allowed", zorder=5)
    if res.sigma_triplet is not None and res.sigma_triplet.max() > 0:
        ax.plot(
            res.T_eV,
            res.sigma_total,
            "k--",
            lw=2.2,
            label="total incl. triplets",
            zorder=5,
        )
    if expt is not None:
        E, S = expt[0], expt[1]
        dS = expt[2] if len(expt) > 2 else None
        ax.errorbar(
            E,
            S,
            yerr=dS,
            fmt="o",
            ms=4.0,
            mfc="white",
            color="crimson",
            lw=1.2,
            ls="--",
            elinewidth=0.9,
            capsize=2.0,
            label=expt_label,
            zorder=6,
        )
    ax.set_xscale("log")
    ax.set_xlim(res.T_eV.min(), res.T_eV.max())
    ax.set_ylim(0, None)
    ax.set_xlabel("incident electron energy  T  (eV)")
    ax.set_ylabel(r"excitation cross section  $\sigma$  ($\rm\AA^2$)")
    nf = len(res.forbidden)
    ax.set_title(
        f"Electron-impact excitation: {res.smiles}  (BEf, {res.n_channels} dipole"
        + (f" + {nf} forbidden" if nf else "")
        + f" + {len(res.triplets)} triplet channels)"
    )
    ax.legend(fontsize=8, framealpha=0.9, loc="best")
    ax.grid(which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _safe(smiles):
    return "".join(c if c.isalnum() else "_" for c in smiles)


if __name__ == "__main__":
    import sys

    try:
        import rdkit, pyscf  # noqa: F401
    except ImportError as e:
        sys.exit(
            f"missing dependency: {e.name}. Activate your venv and/or pip install rdkit pyscf."
        )
    T = np.logspace(np.log10(5), 3, 200)
    for smi in sys.argv[1:] or ["O"]:  # default: water
        res = solve(smi, T, include_triplets=True)
        csv = save_csv(res)
        png = plot_cross_section(res)
        print(f"    wrote {csv} and {png}")
