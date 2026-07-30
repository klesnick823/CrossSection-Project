"""Molecular generalized-oscillator-strength ionization models."""

import numpy as np

from .beb import beb_orbital
from .bed import bed_orbital_smooth, smooth_dipole_cumulative
from .constants import HARTREE, W_COVER, N_COVER
from .structure import geometry_from_smiles, molecular_spin


def form_factors(mol, mo_coeff, xy, Kvecs, batch=2000):
    """Return transition form factors for every state and K vector.

    Closed-shell transition densities are spin-doubled. Open-shell
    alpha and beta blocks are summed once. K vectors are batched to
    limit the size of the AO integral array.
    """
    from pyscf.gto import ft_ao

    Kvecs = np.asarray(Kvecs)
    open_shell = np.ndim(mo_coeff) == 3 or isinstance(mo_coeff, (tuple, list))
    if not open_shell:  # ---- closed shell (RHF/RKS) ----
        nocc = mol.nelectron // 2
        Co, Cv = mo_coeff[:, :nocc], mo_coeff[:, nocc:]
        Daos = [Co @ (np.asarray(X) + np.asarray(Y)) @ Cv.T for X, Y in xy]
        spin = 2.0
    else:  # ---- open shell (UHF/UKS): sum alpha + beta transition densities, no doubling ----
        Ca, Cb = mo_coeff[0], mo_coeff[1]
        na, nb = mol.nelec
        Coa, Cva = Ca[:, :na], Ca[:, na:]
        Cob, Cvb = Cb[:, :nb], Cb[:, nb:]
        Daos = []
        for x, y in xy:
            xa, xb = x
            if isinstance(y, (tuple, list)) and len(y) == 2:
                ya, yb = y  # full TDHF (RPA): de-excitation block present
            else:
                ya = yb = 0.0  # TDA (CIS): no Y block
            Daos.append(
                Coa @ (np.asarray(xa) + ya) @ Cva.T
                + Cob @ (np.asarray(xb) + yb) @ Cvb.T
            )
        spin = 1.0
    eps = np.empty((len(xy), len(Kvecs)), dtype=complex)
    for s in range(0, len(Kvecs), batch):
        Maos = ft_ao.ft_aopair(mol, Kvecs[s : s + batch])  # (nb, nao, nao)
        for n, Dao in enumerate(Daos):
            eps[n, s : s + batch] = spin * np.einsum("kmn,mn->k", Maos, Dao)
    return eps


def _trap(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _state_sigma_n(f_row, lnK, k0, Th, En, ip=None):
    kn = np.sqrt(2 * (Th - En))
    lnmin, lnmax = np.log(k0 - kn), np.log(k0 + kn)
    inside = (lnK > lnmin) & (lnK < lnmax)
    xs = np.concatenate(([lnmin], lnK[inside], [lnmax]))
    fn = np.interp(xs, lnK, f_row)
    if ip is not None:  # Born-Ochkur exchange + interference
        R = np.exp(2 * xs) / (2 * (Th - En + ip))  # K^2 / [2(T - En + I)]
        fn = fn * (1.0 + R * R - R)
    return (2 * np.pi / (Th * En)) * _trap(fn, xs)


def _sphere_grid(L):
    mu, wmu = np.polynomial.legendre.leggauss(
        L + 1
    )  # nodes in [-1,1], weights sum to 2
    nphi = 2 * L + 1
    phi = 2 * np.pi * np.arange(nphi) / nphi
    st = np.sqrt(1.0 - mu**2)
    dirs = np.array(
        [[s * np.cos(p), s * np.sin(p), m] for m, s in zip(mu, st) for p in phi]
    )
    wts = np.array([w / (2 * nphi) for w in wmu for _ in phi])  # sum_mu w =2 -> /2 =1
    return dirs, wts


def _occ_BU(mf):
    mol = mf.mol
    Tkin = mol.intor_symmetric("int1e_kin")
    if np.ndim(mf.mo_coeff) == 3:  # UHF/UKS
        na, nb = mol.nelec
        Coa, Cob = mf.mo_coeff[0][:, :na], mf.mo_coeff[1][:, :nb]
        B = np.concatenate([-mf.mo_energy[0][:na], -mf.mo_energy[1][:nb]]) * HARTREE
        Ua = np.einsum("mi,mn,ni->i", Coa, Tkin, Coa)
        Ub = np.einsum("mi,mn,ni->i", Cob, Tkin, Cob)
        U = np.concatenate([Ua, Ub]) * HARTREE
    else:  # RHF/RKS
        nocc = mol.nelectron // 2
        C = mf.mo_coeff[:, :nocc]
        B = -mf.mo_energy[:nocc] * HARTREE
        U = np.einsum("mi,mn,ni->i", C, Tkin, C) * HARTREE
    return B, U


def _bed_channels(mf, td):
    mol = mf.mol
    E_eV = np.asarray(td.e) * HARTREE
    osc = td.oscillator_strength(gauge="length")
    B, U = _occ_BU(mf)
    if np.ndim(mf.mo_coeff) == 3:  # open shell: alpha then beta spin-orbitals, N=1 each
        na, nb = mol.nelec
        nva = mf.mo_coeff[0].shape[1] - na
        nvb = mf.mo_coeff[1].shape[1] - nb
        N = np.ones(na + nb)
        rows = []
        for x, _y in td.xy:
            xa, xb = x
            wa = np.sum(np.asarray(xa).reshape(na, nva) ** 2, axis=1)
            wb = np.sum(np.asarray(xb).reshape(nb, nvb) ** 2, axis=1)
            rows.append(np.concatenate([wa, wb]))
        W = np.array(rows)
    else:  # closed shell: spatial orbitals, N=2 each
        nocc = mol.nelectron // 2
        N = np.full(nocc, 2.0)
        W = np.array(
            [np.sum(np.asarray(xy[0]).reshape(nocc, -1) ** 2, axis=1) for xy in td.xy]
        )
    W = W / W.sum(axis=1, keepdims=True).clip(min=1e-30)
    return B, U, N, W, osc, E_eV


def gos_bed_sigma(mf, td, T_eV, ip_homo_eV=None):
    """Build the total BED/BEB curve from TD response channels.

    Well-covered channels use BED and sparse channels use BEB. A
    supplied ``ip_homo_eV`` replaces the least-bound threshold. The
    result is in 1e-20 m^2.
    """
    B_i, U_i, N_i, W, osc, E_eV = _bed_channels(mf, td)
    if ip_homo_eV is not None:  # re-anchor the least-bound channel to the corrected IP
        B_i = B_i.copy()
        B_i[int(np.argmin(B_i))] = ip_homo_eV

    sig = np.zeros(len(T_eV))
    for i in range(len(B_i)):  # sum the BED cross section over occupied (spin-)orbitals
        # states ionizing channel i: scaled ejected energy w = (E_n - B_i)/B_i; oscillator
        # strength is the channel-i hole share W[n,i] of each state's optical f.
        states = [
            ((E_eV[n] - B_i[i]) / B_i[i], W[n, i] * osc[n])
            for n in range(len(E_eV))
            if E_eV[n] > B_i[i] and W[n, i] * osc[n] > 1e-10
        ]
        w_max = max((w for w, _ in states), default=0.0)
        covered = len(states) >= N_COVER and w_max >= W_COVER
        rec = smooth_dipole_cumulative(states)
        if covered and rec is not None:  # well-sampled continuum -> BED
            dipole_cum, Ni = rec
            sig += np.array(
                [
                    bed_orbital_smooth(T, B_i[i], U_i[i], N_i[i], dipole_cum, Ni)
                    for T in T_eV
                ]
            )
        else:  # sparse/poorly-reconstructed channel -> BEB (avoids BED overshoot on a bad
            sig += np.array(  # dipole), exactly as orbital_sigma's 'auto' does for the total
                [beb_orbital(T, B_i[i], U_i[i], N_i[i]) for T in T_eV]
            )
    return sig * 1e20


def bed_channel_dipole_sums(mf, td, ip_homo_eV=None):
    """Return captured dipole-strength diagnostics for each BED channel."""
    B_i, U_i, N_i, W, osc, E_eV = _bed_channels(mf, td)
    if (
        ip_homo_eV is not None
    ):  # re-anchor the least-bound channel, as gos_bed_sigma does
        B_i = B_i.copy()
        B_i[int(np.argmin(B_i))] = ip_homo_eV
    out = []
    for i in range(len(B_i)):
        states = [
            ((E_eV[n] - B_i[i]) / B_i[i], W[n, i] * osc[n])
            for n in range(len(E_eV))
            if E_eV[n] > B_i[i] and W[n, i] * osc[n] > 1e-10
        ]
        w_max = max((w for w, _ in states), default=0.0)
        covered = len(states) >= N_COVER and w_max >= W_COVER
        out.append(
            dict(
                B_eV=float(B_i[i]),
                N_occ=float(N_i[i]),
                dipole_sum=float(
                    sum(f for _, f in states)
                ),  # captured Ni for this channel
                n_states=int(len(states)),
                w_max=float(w_max),
                covered=bool(covered),
            )
        )
    return out


def gos_born_sigma(
    mol,
    mo_coeff,
    xy,
    E_ha,
    ip_ha,
    T_eV,
    K_lo=1e-3,
    nK=160,
    sphere_L=None,
    exchange=False,
    verbose_T=None,
):
    """Integrate pseudostate GOS into direct or Born-Ochkur curves.

    ``sphere_L`` controls molecular orientation averaging. Set
    ``exchange='both'`` to return both curves. Results are in
    1e-20 m^2.
    """
    E_ha = np.asarray(E_ha)
    above = E_ha > ip_ha
    E_a = E_ha[above]
    xy_a = [xy[i] for i in range(len(xy)) if above[i]]
    want_both = exchange == "both"
    if len(xy_a) == 0:
        z = np.zeros(len(T_eV))
        return (z, z.copy()) if want_both else z

    Tmax_ha = max(T_eV) / HARTREE
    K_hi = 2.1 * np.sqrt(2 * Tmax_ha)
    Kmag = np.geomspace(K_lo, K_hi, nK)
    if sphere_L is None:
        dirs = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
        wts = np.full(3, 1.0 / 3)
    else:
        dirs, wts = _sphere_grid(sphere_L)
    nd = len(dirs)
    Kvecs = (Kmag[:, None, None] * dirs[None, :, :]).reshape(-1, 3)  # (nK*nd, 3)
    eps = form_factors(mol, mo_coeff, xy_a, Kvecs).reshape(len(xy_a), nK, nd)
    f = (2 * E_a[:, None] / Kmag[None, :] ** 2) * np.einsum(
        "snd,d->sn", np.abs(eps) ** 2, wts
    )  # orientation-averaged GOS, (nstates, nK)

    A0_CONV = 0.2800285  # a0^2 -> 1e-20 m^2
    lnK = np.log(Kmag)

    def _integrate(ipx):  # ipx=None -> direct PWBA; ipx=ip_ha -> Born-Ochkur
        out = np.zeros(len(T_eV))
        for ti, TeV in enumerate(T_eV):
            Th = TeV / HARTREE
            k0 = np.sqrt(2 * Th)
            # Direct PWBA spans all energy losses E_n < T. Born-Ochkur requires the ejected
            # electron to be the SLOWER one, W = E_n - I <= (T-I)/2  <=>  E_n <= (T+I)/2:
            # beyond that the projectile and ejected electron swap roles (the exchange
            # double-count region) and the 1+R^2-R weight diverges. Same w_max = (t-1)/2
            # that Kim-Rudd BEB integrates to.
            emax = Th if ipx is None else 0.5 * (Th + ip_ha)
            out[ti] = A0_CONV * sum(
                _state_sigma_n(f[n], lnK, k0, Th, E_a[n], ipx)
                for n in range(len(E_a))
                if E_a[n] < emax
            )
        return out

    sig_dir = _integrate(None) if (not exchange or want_both) else None
    sig_exc = _integrate(ip_ha) if (exchange is True or want_both) else None

    if verbose_T is not None:
        ipx = ip_ha if exchange is True else None
        ti = int(np.argmin(np.abs(np.asarray(T_eV, float) - verbose_T)))
        Th = T_eV[ti] / HARTREE
        k0 = np.sqrt(2 * Th)
        emax_v = Th if ipx is None else 0.5 * (Th + ip_ha)
        rows = [
            (
                E_a[n] * HARTREE,
                (
                    (_state_sigma_n(f[n], lnK, k0, Th, E_a[n], ipx) * A0_CONV)
                    if E_a[n] < emax_v
                    else 0.0
                ),
            )
            for n in range(len(E_a))
        ]
        tot = sum(r[1] for r in rows) or 1.0
        tag = "Born-Ochkur" if exchange is True else "direct"
        print(
            f"\n  per-state contribution at T = {T_eV[ti]:.0f} eV, {tag} (1e-20 m^2):"
        )
        print("      E(eV)     sigma_n      %")
        for E_eV, sn in sorted(rows, key=lambda r: -r[1]):
            print(f"   {E_eV:8.2f}   {sn:8.4f}    {100 * sn / tot:5.1f}")

    if want_both:
        return sig_dir, sig_exc
    return sig_exc if exchange is True else sig_dir


def _augment_diffuse(symbol, basis, n_diffuse, lmax=1, beta=3.0):
    from pyscf import gto

    base = gto.basis.load(basis, symbol)
    smallest = {}
    for shell in base:
        angular_momentum = shell[0]
        exponents = [primitive[0] for primitive in shell[1:]]
        smallest[angular_momentum] = min(
            smallest.get(angular_momentum, min(exponents)), min(exponents)
        )

    extra = []
    for angular_momentum in range(lmax + 1):
        exponent = smallest.get(angular_momentum, 0.1)
        for index in range(1, n_diffuse + 1):
            extra.append([angular_momentum, [exponent / beta**index, 1.0]])
    return base + extra


def _koopmans_ip_ha(mean_field):
    if np.ndim(mean_field.mo_coeff) == 3:
        alpha = mean_field.mo_energy[0][mean_field.mo_occ[0] > 0]
        beta = mean_field.mo_energy[1][mean_field.mo_occ[1] > 0]
        return -max(alpha.max(), beta.max())
    return -mean_field.mo_energy[mean_field.mo_occ > 0].max()


def _first_ip_ha(molecule, mean_field, method, ip_eV, xc):
    if ip_eV is not None:
        return ip_eV / HARTREE
    if method == "koopmans":
        return _koopmans_ip_ha(mean_field)
    if method != "delta_scf":
        raise ValueError(f"unknown ip_method {method!r}")

    from pyscf import dft, scf

    cation = molecule.copy()
    cation.charge = molecule.charge + 1
    cation.spin = abs(molecule.spin - 1)
    cation.build()
    cation_mf = dft.UKS(cation) if xc else scf.UHF(cation)
    if xc:
        cation_mf.xc = xc
    cation_mf.run()
    if not cation_mf.converged:
        raise RuntimeError("delta_scf: cation SCF did not converge")
    return cation_mf.e_tot - mean_field.e_tot


def _run_reference(molecule, xc, use_rohf):
    from pyscf import dft, scf

    open_shell = molecule.spin != 0
    if xc:
        mean_field = dft.UKS(molecule) if open_shell else dft.RKS(molecule)
        mean_field.xc = xc
        mean_field.run()
    elif use_rohf:
        mean_field = scf.ROHF(molecule).run().to_uhf()
    else:
        solver = scf.UHF if open_shell else scf.RHF
        mean_field = solver(molecule).run()
    if not mean_field.converged:
        raise RuntimeError("SCF did not converge")
    return mean_field


def _reference_name(open_shell, xc, use_rohf):
    if not open_shell:
        return "RKS/" + xc if xc else "RHF"
    if xc:
        return "UKS/" + xc
    return "ROHF->UHF" if use_rohf else "UHF"


def _response_name(open_shell, xc):
    if open_shell:
        return "UTDDFT" if xc else "UTDHF"
    return "TDDFT" if xc else "TDHF"


def _response_roots(molecule, mean_field):
    if molecule.spin != 0:
        alpha, beta = molecule.nelec
        nmo = mean_field.mo_coeff.shape[-1]
        return alpha * (nmo - alpha) + beta * (nmo - beta)
    occupied = molecule.nelectron // 2
    return occupied * (mean_field.mo_coeff.shape[1] - occupied)


def _run_response(mean_field, xc, nroots):
    name = _response_name(mean_field.mol.spin != 0, xc)
    response = mean_field.TDDFT() if xc else mean_field.TDHF()
    response.nstates = nroots
    response.kernel()
    return response, name


def gos_born_cross_section(
    smiles,
    T_eV,
    basis="aug-cc-pVTZ",
    n_diffuse=4,
    sphere_L=6,
    nstates=None,
    exchange=False,
    ip_method="koopmans",
    ip_eV=None,
    xc=None,
    seed=1,
    verbose=False,
    spin=None,
    nK=160,
    diffuse_beta=3.0,
    reference="uhf",
):
    """Calculate molecular GOS-Born variants in 1e-20 m^2.

    ``exchange='bed'`` returns only GOS-BED; ``'all'`` also returns the two
    GOS-Born variants.
    """
    import time

    from pyscf import gto

    rdkit_molecule, atom = geometry_from_smiles(smiles, seed)
    elements = sorted({atom.GetSymbol() for atom in rdkit_molecule.GetAtoms()})
    model_basis = (
        {
            element: _augment_diffuse(element, basis, n_diffuse, beta=diffuse_beta)
            for element in elements
        }
        if n_diffuse > 0
        else basis
    )
    spin = molecular_spin(rdkit_molecule, spin)
    molecule = gto.M(
        atom=atom,
        basis=model_basis,
        unit="Angstrom",
        spin=spin,
        verbose=0,
    )
    open_shell = molecule.spin != 0
    use_rohf = open_shell and not xc and str(reference).lower() == "rohf"
    family = _reference_name(open_shell, xc, use_rohf)
    log = (lambda message: print(message, flush=True)) if verbose else (lambda _: None)

    log(
        f"  [gos] {molecule.natm} atoms, {molecule.nelectron} e- "
        f"(spin {molecule.spin}), nao={molecule.nao_nr()}; running {family} ..."
    )
    started = time.time()
    mean_field = _run_reference(molecule, xc, use_rohf)
    koopmans_ip = _koopmans_ip_ha(mean_field)
    first_ip = _first_ip_ha(molecule, mean_field, ip_method, ip_eV, xc)
    max_roots = _response_roots(molecule, mean_field)
    roots = max_roots if nstates is None else min(nstates, max_roots)
    response_label = _response_name(open_shell, xc)
    threshold_source = ip_method if ip_eV is None else "expt"
    log(
        f"  [gos] {family} done ({time.time()-started:.0f}s); "
        f"IP {koopmans_ip*HARTREE:.2f} -> {first_ip*HARTREE:.2f} "
        f"({threshold_source}) eV; {response_label} over {roots} roots ..."
    )

    started = time.time()
    response, response_label = _run_response(mean_field, xc, roots)
    response_seconds = time.time() - started
    energy_grid = np.asarray(T_eV, float)
    bed_only = exchange == "bed"
    include_bed = exchange in ("bed", "all")

    if bed_only:
        log(
            f"  [gos] {response_label} done ({response_seconds:.0f}s); "
            "assembling GOS-BED ..."
        )
        sigma = gos_bed_sigma(
            mean_field,
            response,
            energy_grid,
            ip_homo_eV=first_ip * HARTREE,
        )
    else:
        direction_count = len(_sphere_grid(sphere_L)[1])
        log(
            f"  [gos] {response_label} done ({response_seconds:.0f}s); "
            f"integrating {nK} K x {direction_count} directions ..."
        )
        sigma = gos_born_sigma(
            molecule,
            mean_field.mo_coeff,
            response.xy,
            response.e,
            first_ip,
            energy_grid,
            sphere_L=sphere_L,
            nK=nK,
            exchange="both" if include_bed else exchange,
        )
        if include_bed:
            gos_bed = gos_bed_sigma(
                mean_field,
                response,
                energy_grid,
                ip_homo_eV=first_ip * HARTREE,
            )
            sigma = (sigma[0], sigma[1], gos_bed)

    bindings, kinetics = _occ_BU(mean_field)
    oscillator_strength = response.oscillator_strength(gauge="length")
    below = np.where((response.e < first_ip) & (oscillator_strength > 1e-3))[0]
    info = dict(
        ip_eV=float(first_ip * HARTREE),
        ip_koopmans_eV=float(koopmans_ip * HARTREE),
        ip_method=threshold_source,
        xc=xc or "HF",
        spin=int(molecule.spin),
        n_above=int((response.e > first_ip).sum()),
        below=[
            (
                float(response.e[index] * HARTREE),
                float(oscillator_strength[index]),
            )
            for index in below
        ],
        basis=basis,
        n_diffuse=n_diffuse,
        sphere_L=sphere_L,
        B_eV=bindings.tolist(),
        U_eV=kinetics.tolist(),
        response=response_label,
        tda_fallback=False,
        channel_dipole=(
            bed_channel_dipole_sums(
                mean_field,
                response,
                ip_homo_eV=first_ip * HARTREE,
            )
            if include_bed
            else None
        ),
    )
    return sigma, info
