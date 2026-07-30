"""Export model cross sections as chemistry TOML and rate tables.

Saved curves are reused when available. Elastic and dissociation data must be supplied separately.
"""

import os

import numpy as np

from rate_coeffs import maxwell_rate
from .species import resolve

# gamma = cp/cv heuristic from the active degrees of freedom at moderate temperature:
# monatomic 5/3, diatomic 7/5, polyatomic ~1.30 (vibrational modes partly active).
_GAMMA_BY_NATOMS = {1: 5.0 / 3.0, 2: 1.4}
_GAMMA_POLYATOMIC = 1.30


def _molecule_folder(name):
    """Return a readable, cross-platform directory name for a molecule."""
    unsafe = '<>:"/\\|?*'
    folder = "".join(
        "_" if c in unsafe or ord(c) < 32 else c for c in name
    ).strip(". ")
    if folder.upper() in {"CON", "PRN", "AUX", "NUL"}:
        folder = f"_{folder}"
    return folder or "molecule"


def _rdkit_mol(smiles):
    from rdkit import Chem

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(f"could not parse SMILES {smiles!r}")
    return Chem.AddHs(m)


def molecular_mass_amu(smiles):
    """Standard molecular weight (amu) from the SMILES via rdkit."""
    from rdkit.Chem import Descriptors

    return float(Descriptors.MolWt(_rdkit_mol(smiles)))


def default_gamma(smiles):
    """Heat-capacity ratio cp/cv from the atom count (monatomic 5/3, diatomic 7/5,
    polyatomic 1.30). Pass gamma explicitly for anything unusual."""
    n = _rdkit_mol(smiles).GetNumAtoms()
    return _GAMMA_BY_NATOMS.get(n, _GAMMA_POLYATOMIC)


def _te_grid(spec):
    lo, hi, n = spec.split(":")
    return np.linspace(float(lo), float(hi), int(n))


# HallThruster.jl loads rate tables on a MEAN-electron-energy grid of 0..255 eV
# (reactions.jl: "Interpolate on grid from 0 to 255 eV of mean electron energy");
# for a Maxwellian EEDF, eps = (3/2) Te.
HET_EPS_GRID = np.arange(0.0, 256.0)


def _write_rate(path, Te, k):
    with open(path, "w") as fh:
        fh.write("Te_eV,k_m3s\n")
        for t, kk in zip(Te, k):
            fh.write(f"{t:.6e},{kk:.6e}\n")


def _write_rate_het(path, eps, k, energy_label=None, energy_eV=None):
    with open(path, "w") as fh:
        if energy_label is not None:
            fh.write(f"{energy_label} (eV): {energy_eV:.4f}\n")
        fh.write("Energy (eV)\tRate coefficient (m^3/s)\n")
        for e, kk in zip(eps, k):
            fh.write(f"{e:.6e}\t{kk:.6e}\n")


def _het_rate(E, sig):
    eps = HET_EPS_GRID
    k = np.zeros_like(eps)
    k[1:] = maxwell_rate(E, sig, eps[1:] / 1.5)
    return eps, k


def _check_grid(E, Te, what, warnings):
    if E.max() < 10.0 * Te.max():
        warnings.append(
            f"{what}: sigma grid ends at {E.max():.0f} eV but Te_max="
            f"{Te.max():.0f} eV samples out to ~{10 * Te.max():.0f} eV; "
            "high-Te rates are truncated"
        )


def _channels_from_result(x):
    from excitation import _bef, _group_pairs

    if x.channel_curves:
        pairs = [(W, c) for (W, _f, _B), c in zip(x.transitions, x.channel_curves)]
    else:
        pairs = [(W, _bef(x.T_eV, W, f, B)) for W, f, B in x.transitions]
    pairs += [(c["W_eV"], c["sigma"]) for c in x.forbidden]
    pairs += [(c["W_eV"], c["sigma"]) for c in x.triplets]
    return _group_pairs(pairs)


def export_chemistry(
    source,
    outdir="chemistry",
    te="1:60:60",
    *,
    fmt="hallthruster",
    per_channel=False,
    min_peak_frac=0.0,
    max_charge=1,
    gamma=None,
    mass=None,
    name=None,
    flow_rate_kg_s=1e-6,
    temperature_K=500.0,
    excitation_channels=None,
    ionization_curve=None,
    elastic_curve=None,
    elastic_file=None,
    extra_reactions=None,
    pipeline_kwargs=None,
    verbose=True,
):
    """Write chemistry TOML and rate files for one species.

    ``source`` may be a computed result or a molecule identifier. Precomputed excitation, ionization, or elastic curves bypass the relevant model step. Returns the TOML path.
    """
    from .pipeline import cross_sections
    from .result import CrossSections

    if isinstance(source, CrossSections):
        res = source
    elif excitation_channels is not None or ionization_curve is not None:
        res = None  # curves supplied directly; no pipeline run needed
    else:
        res = cross_sections(source, verbose=verbose, **(pipeline_kwargs or {}))

    sp = res.species if res is not None else resolve(source)
    sym = sp.label
    het = fmt == "hallthruster"
    Te = _te_grid(te) if isinstance(te, str) else np.asarray(te, float)
    Te_chk = HET_EPS_GRID[1:] / 1.5 if het else Te  # grid-adequacy check range
    ext = "dat" if het else "csv"
    os.makedirs(outdir, exist_ok=True)
    warnings = []

    # ---------------- species block values ----------------
    name = name or sp.fullname or sym
    mass = molecular_mass_amu(sp.smiles) if mass is None else float(mass)
    gamma = default_gamma(sp.smiles) if gamma is None else float(gamma)

    # ---------------- excitation rates ----------------
    exc_entries = []  # (energy_eV, filename)
    chans = E_exc = None
    if excitation_channels is not None:
        E_exc, chans = excitation_channels
        E_exc = np.asarray(E_exc, float)
        chans = [(float(W), np.asarray(c, float)) for W, c in chans]
    elif res is not None and res.excitation is not None:
        chans = _channels_from_result(res.excitation)
        E_exc = res.T_eV
    if chans:
        from excitation import _group_pairs

        chans = _group_pairs(
            chans
        )  # merge degenerate thresholds (sum curves); sorts by W
        _check_grid(E_exc, Te_chk, "excitation", warnings)
        peak = max(c.max() for _, c in chans)
        chans = [(W, c) for W, c in chans if c.max() >= min_peak_frac * peak]

        def _emit_exc(W, sig, fname):
            if het:
                eps, k = _het_rate(E_exc, sig)
                _write_rate_het(
                    os.path.join(outdir, fname), eps, k, "Excitation energy", W
                )
            else:
                _write_rate(
                    os.path.join(outdir, fname), Te, maxwell_rate(E_exc, sig, Te)
                )

        if per_channel:
            for W, c in chans:
                fname = f"excitation_{sym}_{W:.2f}eV.{ext}"
                _emit_exc(W, c, fname)
                exc_entries.append((W, fname))
        else:
            sig_tot = np.sum([c for _, c in chans], axis=0)
            fname = f"excitation_{sym}.{ext}"
            # rate-weighted mean threshold <W>: the single energy-loss-per-event value
            # that represents the lump. Reference Te: mid of the csv grid, or 10 eV for
            # the HallThruster format (representative discharge-plasma temperature).
            Tref = 10.0 if het else Te[len(Te) // 2]
            num = sum(W * maxwell_rate(E_exc, c, [Tref])[0] for W, c in chans)
            den = sum(maxwell_rate(E_exc, c, [Tref])[0] for _, c in chans)
            Wbar = num / den if den > 0 else min(W for W, _ in chans)
            _emit_exc(Wbar, sig_tot, fname)
            exc_entries.append((Wbar, fname))

    # ---------------- ionization rate ----------------
    ion_entry = sig_ion = E_ion = None
    if ionization_curve is not None:
        E_ion, sig_ion = ionization_curve
        E_ion, sig_ion = np.asarray(E_ion, float), np.asarray(sig_ion, float)
    elif res is not None and res.ionization is not None:
        sig_ion, E_ion = res.sigma_ionization, res.T_eV
    if sig_ion is not None:
        _check_grid(E_ion, Te_chk, "ionization", warnings)
        fname = f"ionization_{sym}.{ext}"
        if het:
            nz = sig_ion > 0
            thr = sp.ip_ev or (float(E_ion[nz].min()) if nz.any() else 0.0)
            eps, k = _het_rate(E_ion, sig_ion)
            _write_rate_het(
                os.path.join(outdir, fname), eps, k, "Ionization energy", thr
            )
        else:
            _write_rate(
                os.path.join(outdir, fname), Te, maxwell_rate(E_ion, sig_ion, Te)
            )
        ion_entry = fname

    # ---------------- elastic rate (external cross section, e.g. LXCat) ----------------
    ela_entry = elastic_file  # pre-existing table: entry only, nothing written
    if elastic_curve is not None:
        E_el, sig_el = (np.asarray(a, float) for a in elastic_curve)
        _check_grid(E_el, Te_chk, "elastic", warnings)
        ela_entry = f"elastic_{sym}.{ext}"
        if het:
            eps, k = _het_rate(E_el, sig_el)
            _write_rate_het(os.path.join(outdir, ela_entry), eps, k)  # no energy line
        else:
            _write_rate(
                os.path.join(outdir, ela_entry), Te, maxwell_rate(E_el, sig_el, Te)
            )

    # ---------------- the TOML file ----------------
    L = []
    L.append("[[species]]")
    L.append(f'symbol = "{sym}"')
    L.append(f'name = "{name}"')
    L.append(f"max_charge = {int(max_charge)}")
    L.append(f"gamma = {gamma:.6f}")
    L.append(f"mass = {mass:.4f}")
    L.append(f"flow_rate_kg_s = {flow_rate_kg_s:g}")
    L.append(f"temperature_K = {float(temperature_K):.1f}")
    L.append("")
    L.append("#" + "=" * 36)
    L.append(f"# {sym} reactions")
    L.append("#" + "=" * 36)
    L.append("")
    if ela_entry:
        L.append("[[reactions]]")
        L.append('type = "elastic"')
        L.append(f'target_species = "{sym}"')
        L.append(f'rate_coeff_file = "{ela_entry}"')
        L.append("")
    else:
        L.append(
            "# Elastic scattering is outside the ab initio model's scope -- take it "
            "from an"
        )
        L.append(
            f"# LXCat base set and drop the file next to this config as "
            f"elastic_{sym}.csv:"
        )
        L.append("# [[reactions]]")
        L.append('# type = "elastic"')
        L.append(f'# target_species = "{sym}"')
        L.append(f'# rate_coeff_file = "elastic_{sym}.csv"')
        L.append("")
    for W, fname in exc_entries:
        L.append("[[reactions]]")
        L.append('type = "excitation"')
        L.append(f"energy_eV = {W:.2f}")
        L.append(f'target_species = "{sym}"')
        L.append(f'rate_coeff_file = "{fname}"')
        L.append("")
    if ion_entry:
        L.append("[[reactions]]")
        L.append('type = "electron_impact"')
        L.append(f'equation = "{sym} + e -> {sym}(+) + 2e"')
        L.append(f'rate_coeff_file = "{ion_entry}"')
        L.append("")
    for rx in extra_reactions or []:
        L.append("[[reactions]]")
        for key in (
            "type",
            "equation",
            "energy_eV",
            "target_species",
            "rate_coeff_file",
        ):
            if key in rx:
                v = rx[key]
                L.append(
                    f"{key} = {v}" if isinstance(v, (int, float)) else f'{key} = "{v}"'
                )
        L.append("")
    for w in warnings:
        L.append(f"# WARNING: {w}")
    path = os.path.join(outdir, f"{sym}_chemistry.toml")
    with open(path, "w") as fh:
        fh.write("\n".join(L).rstrip() + "\n")

    if verbose:
        n_exc = len(exc_entries)
        grid = (
            "eps 0-255 eV (HallThruster)" if het else f"Te {Te.min():g}-{Te.max():g} eV"
        )
        print(
            f"wrote {path}  ({n_exc} excitation entr{'y' if n_exc == 1 else 'ies'}"
            f"{' + ionization' if ion_entry else ''}"
            f"{' + elastic' if ela_entry else ''}; {grid})"
        )
        for w in warnings:
            print(f"  WARNING: {w}")
    return path


# ================================================================ auto pipeline
# Existing model output locations, in preference order relative to base_dir.
# {label} is the registered species label.
EXCITATION_SEARCH = [
    os.path.join("validation_data", "excitation data", "{label}_excitation.csv"),
    os.path.join("model_output", "data", "{label}_excitation.csv"),
]
IONIZATION_SEARCH = [
    os.path.join("results", "{label}", "ionization_cross_sections.csv"),
    os.path.join("results", "{label}", "cross_sections.csv"),
]
ELASTIC_SEARCH = [  # LXCat-format sets carrying an ELASTIC block
    "LXCat_{label}_base.txt",
    "{label}_swarm_swapped_set.txt",
    os.path.join("swarm_output", "{label}_swapped_set.txt"),
]


def _find_existing(patterns, label, base_dir):
    for pattern in patterns:
        path = os.path.join(base_dir, pattern.format(label=label))
        if os.path.exists(path):
            return path
    return None


def elastic_from_lxcat(path, species):
    """(E_eV, sigma_A2) of the ELASTIC (or EFFECTIVE) block for `species` in an
    LXCat-format text file. LXCat tabulates sigma in m^2; converted to A^2 here.
    Raises ValueError if the file has no matching block."""
    kind = None
    target_ok = False
    rows = []
    in_data = False
    best = None
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if s in ("ELASTIC", "EFFECTIVE", "MOMENTUM"):
                kind, target_ok, rows, in_data = s, False, [], False
                continue
            if kind and not target_ok:
                if s:  # first nonempty line = target
                    target_ok = s == species
                    if not target_ok:
                        kind = None
                continue
            if kind and target_ok:
                if s.startswith("-----"):
                    if in_data:  # closing rule: block done
                        cur = np.array(rows, float)
                        # prefer ELASTIC over EFFECTIVE if both present
                        if best is None or (kind == "ELASTIC" and best[0] != "ELASTIC"):
                            best = (kind, cur)
                        kind, in_data = None, False
                    else:
                        in_data = True
                    continue
                if in_data:
                    parts = s.split()
                    if len(parts) >= 2:
                        rows.append((float(parts[0]), float(parts[1])))
    if best is None:
        raise ValueError(f"no ELASTIC/EFFECTIVE block for {species!r} in {path}")
    data = best[1]
    return data[:, 0], data[:, 1] / 1e-20  # m^2 -> A^2


def _read_ionization_csv(path, col=None):
    with open(path) as fh:
        names = fh.readline().strip().split(",")
    col = col or ("sigma_ionization_A2" if "sigma_ionization_A2" in names else "sigma")
    if col not in names:
        raise ValueError(f"column {col!r} not found in {path} (columns: {names})")
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return d[:, names.index("T_eV")], d[:, names.index(col)]


def _load_config(config):
    if config is None:
        return {}, {}
    if isinstance(config, dict):
        cfg = config
    else:
        import tomllib

        with open(config, "rb") as fh:
            cfg = tomllib.load(fh)
    return dict(cfg.get("defaults", {})), {
        k: dict(v) for k, v in cfg.get("species", {}).items()
    }


def _combined_toml_text(path, outdir):
    """Read a species TOML and make its rate paths relative to the combined file."""
    folder = os.path.relpath(os.path.dirname(path), outdir).replace(os.sep, "/")
    marker = 'rate_coeff_file = "'
    lines = []
    with open(path) as fh:
        for line in fh:
            if folder != "." and line.startswith(marker):
                end = line.find('"', len(marker))
                if end >= 0:
                    filename = line[len(marker) : end]
                    if not os.path.isabs(filename):
                        line = (
                            f'{marker}{folder}/{filename}"'
                            f"{line[end + 1:]}"
                        )
            lines.append(line)
    return "".join(lines)


def generate_chemistry_files(
    molecules,
    outdir="chemistry",
    te="1:60:60",
    *,
    fmt="hallthruster",
    per_channel=False,
    min_peak_frac=0.0,
    ion_level="beb",
    compute_missing_excitation=False,
    combined="chemistry.toml",
    base_dir=".",
    overrides=None,
    config=None,
    verbose=True,
    **species_defaults,
):
    """Generate chemistry TOML and rate files for one or more species.

    Each species is written beneath ``outdir`` in a folder named for its label, or
    its configured ``name`` when supplied. Saved curves are preferred; missing
    curves may be computed. Per-species files
    can be combined into one multi-species chemistry file.
    """
    cfg_defaults, cfg_species = _load_config(config)
    if molecules == "all" or molecules == ["all"]:
        from .species import REGISTRY

        molecules = [s.label for s in REGISTRY]
    written = []
    for mol in molecules:
        sp = resolve(mol)
        chans = curve = None
        exc_csv = _find_existing(EXCITATION_SEARCH, sp.label, base_dir)
        if exc_csv:
            from scripts.export.rates import read_excitation

            E, raw = read_excitation(exc_csv)
            if raw:
                chans = (E, raw)
            if verbose:
                print(f"{sp.label}: excitation from {exc_csv} ({len(raw)} channels)")
        ion_csv = _find_existing(IONIZATION_SEARCH, sp.label, base_dir)
        if ion_csv:
            curve = _read_ionization_csv(ion_csv)
            if verbose:
                print(f"{sp.label}: ionization from {ion_csv}")

        if chans is None and compute_missing_excitation:
            from .pipeline import excitation_cross_section

            if verbose:
                print(
                    f"{sp.label}: no excitation CSV found -- running the excitation "
                    "model (this is the expensive step)"
                )
            x = excitation_cross_section(sp.smiles, verbose=verbose)
            chans = (x.T_eV, _channels_from_result(x))
        if curve is None:
            from .pipeline import ionization_cross_section
            from .species import DEFAULT_T_EV

            if verbose:
                print(
                    f"{sp.label}: no ionization CSV found -- computing {ion_level.upper()}"
                )
            r = ionization_cross_section(
                sp.smiles, DEFAULT_T_EV, level=ion_level, verbose=verbose
            )
            curve = (DEFAULT_T_EV, r.sigma)
            # cache where the discovery step looks first, so reruns skip the SCF
            cache_dir = os.path.join(base_dir, "results", sp.label)
            cache = os.path.join(cache_dir, "ionization_cross_sections.csv")
            if not os.path.exists(cache):
                os.makedirs(cache_dir, exist_ok=True)
                np.savetxt(
                    cache,
                    np.column_stack(curve),
                    delimiter=",",
                    header="T_eV,sigma_ionization_A2",
                    comments="",
                    fmt="%.6e",
                )
        if chans is None:
            print(
                f"  WARNING: {sp.label}: no excitation data (run scripts.validation.excitation / "
                "scripts.generate.excitation first, or pass compute_missing_excitation=True); "
                "writing the ionization-only chemistry file."
            )

        kw = dict(species_defaults)
        kw.update(cfg_defaults)
        kw.update((overrides or {}).get(sp.label, {}))
        kw.update(cfg_species.get(sp.label, {}))
        folder_name = kw.get("name") or sp.label
        species_outdir = os.path.join(outdir, _molecule_folder(folder_name))

        # elastic: an explicit pre-existing rate file wins, then the per-species lxcat
        # config key, then the known LXCat locations
        elastic = None
        lx = kw.pop("lxcat", None)
        if kw.get("elastic_file"):
            lx = None
        else:
            lx = (
                os.path.join(base_dir, lx)
                if lx
                else _find_existing(ELASTIC_SEARCH, sp.label, base_dir)
            )
        if lx:
            try:
                elastic = elastic_from_lxcat(lx, sp.label)
                if verbose:
                    print(f"{sp.label}: elastic from {lx}")
            except (ValueError, OSError) as e:
                print(f"  WARNING: {sp.label}: no elastic block usable in {lx} ({e})")

        written.append(
            export_chemistry(
                sp.smiles,
                outdir=species_outdir,
                te=te,
                fmt=fmt,
                per_channel=per_channel,
                min_peak_frac=min_peak_frac,
                excitation_channels=chans,
                ionization_curve=curve,
                elastic_curve=elastic,
                verbose=verbose,
                **kw,
            )
        )

    if combined and len(written) > 1:
        # arrays-of-tables concatenate cleanly: one multi-species TOML like the sample
        path = os.path.join(outdir, combined)
        with open(path, "w") as fh:
            fh.write("\n".join(_combined_toml_text(p, outdir) for p in written))
        if verbose:
            print(f"wrote {path}  (combined, {len(written)} species)")
        written.append(path)
    return written


# ================================================================ CLI
def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m xsec.chemistry",
        description="export model cross sections as a plasma-chemistry TOML + rate CSVs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "molecules",
        nargs="+",
        metavar="molecule",
        help="registry labels or SMILES, or 'all' for every registry species. "
        "Without --from-* flags, existing model CSVs are auto-discovered "
        "(validation_data/, model_output/, results/) and a missing "
        "ionization curve is computed at --ion-level.",
    )
    p.add_argument(
        "--from-excitation",
        dest="exc_csv",
        default=None,
        help="explicit excitation CSV (excitation.save_csv per-channel format; "
        "single molecule only)",
    )
    p.add_argument(
        "--from-ionization",
        dest="ion_csv",
        default=None,
        help="explicit ionization CSV with a sigma column (single molecule only)",
    )
    p.add_argument(
        "--ion-level",
        default="beb",
        choices=["beb", "bed", "gos-bed", "hybrid"],
        help="model level when the ionization curve must be computed "
        "(default: beb, cheap)",
    )
    p.add_argument(
        "--compute-missing",
        action="store_true",
        help="run the full excitation model for species with no excitation CSV "
        "(pyscf; expensive)",
    )
    p.add_argument(
        "--combined",
        default="chemistry.toml",
        help="filename of the combined multi-species TOML (written when more "
        "than one molecule is given; 'none' disables)",
    )
    p.add_argument(
        "--config",
        default=None,
        help="optional chemistry config TOML with [defaults] values and "
        "[species.<label>] overrides, including LXCat elastic sources",
    )
    p.add_argument(
        "--ion-col",
        default=None,
        help="ionization sigma column (default: sigma_ionization_A2, then sigma)",
    )
    p.add_argument(
        "--format",
        default="hallthruster",
        dest="fmt",
        choices=["hallthruster", "csv"],
        help="rate-file format: HallThruster.jl .dat tables on the mean-energy "
        "grid 0..255 eV (default), or plain Te_eV,k_m3s CSVs",
    )
    p.add_argument(
        "--te",
        default="1:60:60",
        help="Te grid eV as min:max:n (csv format only; default 1:60:60)",
    )
    p.add_argument(
        "--per-channel",
        action="store_true",
        help="one excitation entry per channel instead of the lumped default",
    )
    p.add_argument(
        "--min-peak-frac",
        type=float,
        default=0.0,
        help="drop channels below this fraction of the strongest peak",
    )
    p.add_argument("--max-charge", type=int, default=1)
    p.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="cp/cv (default: 5/3 monatomic, 7/5 diatomic, 1.30 polyatomic)",
    )
    p.add_argument(
        "--mass", type=float, default=None, help="amu (default: rdkit MolWt)"
    )
    p.add_argument(
        "--name", default=None, help="species name (default: registry fullname)"
    )
    p.add_argument(
        "--flow-rate",
        type=float,
        default=1e-6,
        dest="flow_rate",
        help="flow_rate_kg_s written to the species block (default 1e-6)",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=500.0,
        help="temperature_K written to the species block (default 500)",
    )
    p.add_argument("--outdir", default="chemistry")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    if args.exc_csv or args.ion_csv:  # explicit single-molecule mode
        if len(args.molecules) != 1 or args.molecules == ["all"]:
            p.error("--from-excitation/--from-ionization apply to a single molecule")
        chans = curve = None
        if args.exc_csv:
            from scripts.export.rates import read_excitation

            E, raw = read_excitation(args.exc_csv)
            if not raw:
                p.error(
                    f"no excitation channel columns (chN_/xN_/tN_) in {args.exc_csv}"
                )
            chans = (E, raw)
        if args.ion_csv:
            try:
                curve = _read_ionization_csv(args.ion_csv, args.ion_col)
            except ValueError as e:
                p.error(str(e))
        molecule = args.molecules[0]
        species_outdir = os.path.join(
            args.outdir,
            _molecule_folder(args.name or resolve(molecule).label),
        )
        export_chemistry(
            molecule,
            outdir=species_outdir,
            te=args.te,
            fmt=args.fmt,
            per_channel=args.per_channel,
            min_peak_frac=args.min_peak_frac,
            max_charge=args.max_charge,
            gamma=args.gamma,
            mass=args.mass,
            name=args.name,
            flow_rate_kg_s=args.flow_rate,
            temperature_K=args.temperature,
            excitation_channels=chans,
            ionization_curve=curve,
            verbose=not args.quiet,
        )
        return

    per_species = {}  # auto pipeline mode
    if args.gamma is not None or args.mass is not None or args.name is not None:
        if len(args.molecules) != 1:
            p.error("--gamma/--mass/--name apply to a single molecule")
        per_species = {
            resolve(args.molecules[0]).label: {
                k: v
                for k, v in (
                    ("gamma", args.gamma),
                    ("mass", args.mass),
                    ("name", args.name),
                )
                if v is not None
            }
        }
    generate_chemistry_files(
        args.molecules,
        outdir=args.outdir,
        te=args.te,
        fmt=args.fmt,
        per_channel=args.per_channel,
        min_peak_frac=args.min_peak_frac,
        ion_level=args.ion_level,
        compute_missing_excitation=args.compute_missing,
        combined=None if args.combined == "none" else args.combined,
        overrides=per_species,
        config=args.config,
        verbose=not args.quiet,
        max_charge=args.max_charge,
        flow_rate_kg_s=args.flow_rate,
        temperature_K=args.temperature,
    )


if __name__ == "__main__":
    main()
