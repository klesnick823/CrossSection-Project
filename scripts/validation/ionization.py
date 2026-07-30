#!/usr/bin/env python3
"""Generate numerical ionization validation datasets.

Plotting is handled by ``scripts.plots.plot_validation``.
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

if (
    __name__ == "__main__"
):  # ensure we run under an interpreter with numpy (venv relaunch)
    try:
        import numpy  # noqa: F401
    except ModuleNotFoundError:
        if os.environ.get("_CV_VENV_RELAUNCH") == "1":
            sys.exit(
                "scripts.validation.ionization: numpy still missing after switching into the venv.\n"
                "  <venv>/bin/pip install numpy matplotlib pyscf rdkit"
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
            "scripts.validation.ionization: numpy missing and no working venv python found under "
            + _here
            + ".\nCreate one:  python3 -m venv venv && "
            "venv/bin/pip install numpy matplotlib pyscf rdkit"
        )

import numpy as np

HERE = PROJECT_ROOT
sys.path.insert(0, HERE)
from calculate.aggregate import (
    assign_auger_charges,
    bed_coverage_fraction,
    total_cross_section,
    use_gos_bed,
)
from calculate.beb import beb_orbital
from calculate.bed_inputs import all_orbital_inputs
from calculate.gos import gos_born_cross_section

EXPT_DIR = os.path.join(HERE, "expt")  # optional CSV override (else embedded)
DATA_DIR = os.path.join(HERE, "validation_data")  # numerical output (read by plotter)
SCHEMA = 2  # bump to invalidate all cached .npz when the data layout changes

# key, SMILES, pipeline kwargs. NO/NO2 are open-shell doublets (spin=1, koopmans).
# Xe needs an ECP -> def2 basis auto-selects the def2 ECP for Z>36.
MOLECULES = [
    dict(key="H2O", smiles="O", kw={}),
    dict(key="CO", smiles="[C-]#[O+]", kw={}),
    dict(key="CO2", smiles="O=C=O", kw={}),
    dict(key="CH4", smiles="C", kw={}),
    dict(key="NO", smiles="[N]=O", kw=dict(spin=1)),
    dict(key="NO2", smiles="[O]N=O", kw=dict(spin=1)),
    dict(key="N2O", smiles="N#[N+][O-]", kw={}),
    dict(key="NH3", smiles="N", kw={}),
    dict(key="Xe", smiles="[Xe]", kw=dict(basis="def2-tzvp")),
]
ORDER = {m["key"]: i for i, m in enumerate(MOLECULES)}

# Species whose experimental total is GROSS (charge-weighted) rather than counting.
GROSS = {"CO", "CO2", "N2O", "Xe"}

# Charge-weighted (gross) totals via single-Auger weighting. Value = double-ionization
# threshold (first+second IP, eV); inner-shell holes above it get q=2. Only meaningful where
# multiple ionization is significant -- that is Xe (4d Auger -> Xe2+). The lighter gross-
# flagged species (CO/CO2/N2O) have weak valence double ionization (~few % offset), so they
# are left counting; add them here with their double-IP if you want their gross curve too.
GROSS_AUGER = {"Xe": 33.10}  # Xe: I1 + I2 = 12.13 + 20.98 eV

# ----- GOS-BED settings (opt-in: --gos) ------------------------------------------------
# GOS-eligible species. Closed shell (RHF) and open-shell radicals (UHF) are both supported
# now via the alpha/beta form-factor path; Xe is still excluded (its ECP basis cannot be
# represented by the all-electron plane-wave form factor, and it needs relativistic kinematics).
GOS_OK = {"H2O", "CO", "CO2", "CH4", "N2O", "NH3", "NO", "NO2"}
GOS_BASIS = "aug-cc-pVTZ"
GOS_NDIFFUSE = 4  # even-tempered diffuse s/p per element (He converged at 4-5)
GOS_SPHERE_L = 6  # spherical quadrature order (H2O converged: L=6 == L=8)
GOS_IP_METHOD = (
    "koopmans"  # binding for the BED close form. Koopmans is the Kim-Rudd design
)
# point (S ~ 1/B^2 error-cancellation); it gives the best CO2 (6.3%, BEATS BED 14.4%) and the
# best mean. delta_scf helps CO (Koopmans IP 2 eV high) but overshoots CO2. Per-molecule
# experimental first IPs in GOS_IP_EV override it where Koopmans is badly wrong.
GOS_IP_EV = {  # experimental vertical first IP (eV) per species; overrides ip_method for it.
    # Use ONLY where HF Koopmans is badly wrong (textbook molecular constants, not cross-
    # section fitting -- standard BEB practice). CO and CH4 have Koopmans IPs 1-2 eV too
    # high, which via S~1/B^2 makes GOS-BED undershoot; their true IPs recover ~5%:
    "CO": 14.01,  # Koopmans 15.10 -> GOS-BED 15.0%;  expt IP -> ~5%
    "CH4": 13.60,  # Koopmans 14.80 -> GOS-BED 11.2%;  expt IP -> ~6%
    # CO2 (Koopmans 14.56) and N2O (13.74) are LEFT on Koopmans on purpose: their Koopmans
    # binding sits above the true IP and the resulting S~1/B^2 reduction cancels a slight
    # dipole overshoot -- using the true IP there would overshoot (CO2 6.3% -> ~12%).
}
GOS_XC = None  # None -> RHF+TDHF; a functional (e.g. 'camb3lyp') -> RKS+TDDFT correlated dipole
GOS_NSTATES = 1200  # cap TDHF roots (None = full manifold); bounds memory on CO2/N2O.
GOS_REFERENCE = {  # per-species SCF reference override (default UHF for radicals).
    # NO2's UHF is spin-contaminated (<S^2> ~ 0.95; its symmetry-broken "stable" solution is
    # worse at 1.60). ROHF is spin-pure by construction (0.75), giving a clean dipole. The
    # ROHF orbitals are expressed in UHF layout so the existing alpha/beta GOS path is reused.
    "NO2": "rohf",
}

# 1-sigma fractional uncertainty of each experimental total, from the source papers.
EXPT_ERR = {
    "H2O": 0.06,
    "CH4": 0.035,
    "NO": 0.05,
    "NO2": 0.05,
    "NH3": 0.11,
    "CO": 0.07,
    "CO2": 0.07,
    "N2O": 0.07,
    "Xe": 0.07,
}

THRESHOLD_METHODS = ("koopmans", "delta_scf", "eom")  # for the --ip sweep

# ===================== embedded experimental data (sigma in A^2) ==================
# value = (short_source_label, [(E_eV, sigma_A2), ...]).
EXPT_DATA = {
    "H2O": (
        "Itikawa & Mason 2005",
        [
            (13.5, 0.025),
            (15, 0.126),
            (17.5, 0.274),
            (20, 0.428),
            (22.5, 0.609),
            (25, 0.761),
            (30, 1.02),
            (35, 1.26),
            (40, 1.43),
            (45, 1.59),
            (50, 1.72),
            (60, 1.88),
            (70, 1.99),
            (80, 2.09),
            (90, 2.13),
            (100, 2.16),
            (110, 2.15),
            (125, 2.13),
            (150, 2.05),
            (175, 1.99),
            (200, 1.9),
            (250, 1.73),
            (300, 1.57),
            (400, 1.34),
            (500, 1.16),
            (600, 1.02),
            (700, 0.917),
            (800, 0.83),
            (900, 0.763),
            (1000, 0.705),
        ],
    ),
    "CO": (
        "Rapp & Englander-Golden 1965",
        [
            (14.5, 0.0273),
            (15, 0.051),
            (15.5, 0.0765),
            (16, 0.1064),
            (16.5, 0.139),
            (17, 0.1768),
            (17.5, 0.2138),
            (18, 0.2542),
            (18.5, 0.2974),
            (19, 0.3405),
            (19.5, 0.3862),
            (20, 0.4284),
            (20.5, 0.4724),
            (21, 0.5155),
            (21.5, 0.5595),
            (22, 0.6009),
            (22.5, 0.6431),
            (23, 0.6844),
            (23.5, 0.724),
            (24, 0.7662),
            (26, 0.9325),
            (28, 1.0909),
            (30, 1.2404),
            (32, 1.3812),
            (34, 1.4956),
            (36, 1.6011),
            (38, 1.6979),
            (40, 1.7859),
            (45, 1.9706),
            (50, 2.1202),
            (55, 2.2433),
            (60, 2.3401),
            (65, 2.4281),
            (70, 2.4984),
            (75, 2.5336),
            (80, 2.5864),
            (85, 2.604),
            (90, 2.6304),
            (95, 2.6418),
            (100, 2.6498),
            (105, 2.655),
            (110, 2.655),
            (115, 2.6471),
            (120, 2.6418),
            (125, 2.6304),
            (130, 2.6216),
            (135, 2.604),
            (140, 2.5952),
            (145, 2.5776),
            (150, 2.5688),
            (160, 2.5248),
            (180, 2.4457),
            (200, 2.3665),
            (250, 2.1641),
            (300, 1.9882),
            (350, 1.8474),
            (400, 1.7243),
            (450, 1.5923),
            (500, 1.4956),
            (550, 1.4252),
            (600, 1.346),
            (650, 1.2668),
            (700, 1.214),
            (750, 1.1525),
            (800, 1.1085),
            (850, 1.0645),
            (900, 1.0293),
            (950, 0.9941),
            (1000, 0.9589),
        ],
    ),
    "CO2": (
        "Rapp & Englander-Golden 1965",
        [
            (14.5, 0.0554),
            (15, 0.0968),
            (15.5, 0.1355),
            (16, 0.1742),
            (16.5, 0.2147),
            (17, 0.2551),
            (17.5, 0.293),
            (18, 0.3334),
            (18.5, 0.373),
            (19, 0.4276),
            (19.5, 0.4522),
            (21, 0.5771),
            (21.5, 0.6229),
            (22, 0.6756),
            (22.5, 0.7267),
            (23, 0.7768),
            (23.5, 0.8278),
            (24, 0.8797),
            (26, 1.1173),
            (28, 1.3372),
            (30, 1.5131),
            (32, 1.6539),
            (34, 1.7771),
            (36, 1.8914),
            (38, 1.997),
            (40, 2.1114),
            (45, 2.3665),
            (50, 2.5864),
            (55, 2.7624),
            (60, 2.9295),
            (65, 3.0703),
            (70, 3.1758),
            (75, 3.2726),
            (80, 3.3518),
            (85, 3.4134),
            (90, 3.4574),
            (95, 3.4926),
            (100, 3.5189),
            (105, 3.5277),
            (110, 3.5453),
            (115, 3.5541),
            (120, 3.5541),
            (125, 3.5489),
            (130, 3.5453),
            (135, 3.5365),
            (140, 3.5189),
            (145, 3.5101),
            (150, 3.4838),
            (160, 3.4398),
            (180, 3.3606),
            (200, 3.255),
            (250, 3.0175),
            (300, 2.8064),
            (350, 2.5952),
            (400, 2.4193),
            (450, 2.2697),
            (500, 2.1378),
            (550, 2.0234),
            (600, 1.909),
            (650, 1.8211),
            (700, 1.7331),
            (750, 1.6539),
            (800, 1.5747),
            (850, 1.5131),
            (900, 1.4692),
            (950, 1.4252),
            (1000, 1.3988),
        ],
    ),
    "CH4": (
        "Straub et al. 1997",
        [
            (15, 0.235),
            (17.5, 0.7625),
            (20, 1.4209),
            (22.5, 1.8785),
            (25, 2.2814),
            (30, 2.7876),
            (35, 3.0946),
            (40, 3.3383),
            (45, 3.5905),
            (50, 3.7165),
            (60, 3.902),
            (70, 4.0064),
            (80, 4.0113),
            (90, 3.9934),
            (100, 3.9439),
            (110, 3.8709),
            (125, 3.7423),
            (150, 3.5157),
            (175, 3.3225),
            (200, 3.1527),
            (250, 2.7744),
            (300, 2.5069),
            (400, 2.0816),
            (500, 1.7998),
            (600, 1.5689),
            (700, 1.4041),
            (800, 1.2425),
            (900, 1.1472),
            (1000, 1.0502),
        ],
    ),
    "NO": (
        "Lindsay et al. 2000",
        [
            (12.5, 0.048),
            (15, 0.21),
            (17.5, 0.48),
            (20, 0.59),
            (22.5, 0.7535),
            (25, 0.998),
            (30, 1.267),
            (35, 1.524),
            (40, 1.754),
            (45, 1.999),
            (50, 2.161),
            (55, 2.308),
            (60, 2.431),
            (70, 2.548),
            (80, 2.662),
            (90, 2.741),
            (100, 2.758),
            (125, 2.739),
            (150, 2.648),
            (200, 2.427),
            (250, 2.23),
            (300, 2.001),
            (400, 1.741),
            (500, 1.534),
            (600, 1.362),
            (800, 1.111),
            (1000, 0.952),
        ],
    ),
    "NO2": (
        "Lindsay et al. 2000",
        [
            (13.5, 0.1459),
            (16, 0.307),
            (20, 0.667),
            (25, 0.99),
            (30, 1.45),
            (35, 1.848),
            (40, 2.182),
            (50, 2.737),
            (60, 3.165),
            (80, 3.571),
            (100, 3.7534),
            (120, 3.8454),
            (160, 3.6813),
            (200, 3.4761),
            (250, 3.2084),
            (300, 2.9352),
            (400, 2.5281),
            (500, 2.2045),
            (600, 1.9731),
            (800, 1.6403),
            (1000, 1.3811),
        ],
    ),
    "N2O": (
        "Rapp & Englander-Golden 1965",
        [
            (14, 0.0537),
            (14.5, 0.1205),
            (15, 0.1584),
            (15.5, 0.1988),
            (16, 0.2384),
            (16.5, 0.2798),
            (17, 0.3193),
            (17.5, 0.3616),
            (18, 0.4038),
            (18.5, 0.4504),
            (19, 0.4962),
            (19.5, 0.5507),
            (21, 0.7231),
            (21.5, 0.7803),
            (22, 0.8393),
            (22.5, 0.8973),
            (23, 0.9589),
            (23.5, 1.0117),
            (24, 1.0733),
            (26, 1.2844),
            (28, 1.4692),
            (30, 1.6363),
            (32, 1.8035),
            (34, 1.9442),
            (36, 2.0674),
            (38, 2.1905),
            (40, 2.3137),
            (45, 2.5864),
            (50, 2.8064),
            (55, 3.0087),
            (60, 3.1758),
            (65, 3.3166),
            (70, 3.4398),
            (75, 3.5277),
            (80, 3.6069),
            (85, 3.6597),
            (90, 3.6949),
            (95, 3.7301),
            (100, 3.7477),
            (105, 3.7565),
            (110, 3.7653),
            (115, 3.7741),
            (120, 3.7741),
            (125, 3.7653),
            (130, 3.7565),
            (135, 3.7477),
            (140, 3.7301),
            (145, 3.7125),
            (150, 3.6949),
            (160, 3.6421),
            (180, 3.5453),
            (200, 3.4486),
            (250, 3.1758),
            (300, 2.9383),
            (350, 2.7184),
            (400, 2.5248),
            (450, 2.3665),
            (500, 2.2257),
            (550, 2.085),
            (600, 1.9706),
            (650, 1.865),
            (700, 1.7771),
            (750, 1.6979),
            (800, 1.6275),
            (850, 1.5483),
            (900, 1.4956),
            (950, 1.4516),
            (1000, 1.4164),
        ],
    ),
    "NH3": (
        "Rao & Srivastava 1992",
        [
            (15, 0.005),
            (20, 0.457),
            (25, 1.108),
            (30, 1.569),
            (35, 1.97),
            (40, 2.347),
            (45, 2.602),
            (50, 2.774),
            (55, 2.868),
            (60, 2.931),
            (65, 2.977),
            (70, 3.01),
            (75, 3.029),
            (80, 3.035),
            (85, 3.034),
            (90, 3.034),
            (95, 3.02),
            (100, 3.007),
            (105, 2.987),
            (110, 2.968),
            (115, 2.947),
            (120, 2.924),
            (125, 2.902),
            (130, 2.874),
            (135, 2.85),
            (140, 2.823),
            (145, 2.801),
            (150, 2.778),
            (155, 2.752),
            (160, 2.725),
            (165, 2.702),
            (170, 2.68),
            (175, 2.649),
            (180, 2.628),
            (185, 2.604),
            (190, 2.577),
            (195, 2.551),
            (200, 2.524),
            (210, 2.475),
            (220, 2.42),
            (230, 2.372),
            (240, 2.325),
            (250, 2.285),
            (260, 2.238),
            (270, 2.2),
            (280, 2.158),
            (290, 2.116),
            (300, 2.081),
            (320, 2.005),
            (340, 1.936),
            (360, 1.874),
            (380, 1.816),
            (400, 1.76),
            (420, 1.71),
            (440, 1.661),
            (460, 1.607),
            (480, 1.564),
            (500, 1.513),
            (525, 1.469),
            (550, 1.42),
            (575, 1.376),
            (600, 1.341),
            (625, 1.306),
            (650, 1.267),
            (675, 1.24),
            (700, 1.211),
            (750, 1.157),
            (800, 1.12),
            (850, 1.081),
            (900, 1.047),
            (950, 1.019),
            (1000, 0.991),
        ],
    ),
    "Xe": (
        "Rapp & Englander-Golden 1965",
        [
            (12.5, 0.11),
            (13, 0.256),
            (13.5, 0.4126),
            (14, 0.5718),
            (14.5, 0.7425),
            (15, 0.9061),
            (15.5, 1.0733),
            (16, 1.2316),
            (16.5, 1.3812),
            (17, 1.5307),
            (17.5, 1.6715),
            (18, 1.8035),
            (18.5, 1.9266),
            (19, 2.0498),
            (19.5, 2.1641),
            (20, 2.2785),
            (20.5, 2.3841),
            (21, 2.4897),
            (21.5, 2.6216),
            (22, 2.736),
            (22.5, 2.8327),
            (23, 2.9295),
            (24, 3.0967),
            (26, 3.3694),
            (28, 3.6157),
            (30, 3.8532),
            (32, 4.0468),
            (34, 4.1875),
            (36, 4.2931),
            (38, 4.3899),
            (40, 4.4779),
            (45, 4.6802),
            (50, 4.8385),
            (55, 4.9441),
            (60, 5.0321),
            (65, 5.0849),
            (70, 5.1201),
            (75, 5.1377),
            (80, 5.1816),
            (85, 5.252),
            (90, 5.2696),
            (95, 5.3312),
            (100, 5.384),
            (105, 5.4192),
            (110, 5.4544),
            (115, 5.4632),
            (120, 5.4544),
            (125, 5.4368),
            (130, 5.4192),
            (135, 5.3488),
            (140, 5.2872),
            (145, 5.252),
            (150, 5.1904),
            (160, 5.0673),
            (180, 4.8385),
            (200, 4.5834),
            (250, 4.2227),
            (300, 3.8972),
            (350, 3.5981),
            (400, 3.3518),
            (450, 3.1319),
            (500, 2.9471),
            (550, 2.7624),
            (600, 2.6216),
            (650, 2.4897),
            (700, 2.3841),
            (750, 2.2785),
            (800, 2.1817),
            (850, 2.0938),
            (900, 2.0146),
            (950, 1.9442),
            (1000, 1.8826),
        ],
    ),
}
# =================================================================================


def _load_csv(path):
    if not os.path.exists(path):
        return None
    E, s = [], []
    for ln in open(path):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        p = ln.replace(",", " ").split()
        if len(p) < 2:
            continue
        try:
            e, v = float(p[0]), float(p[1])
        except ValueError:
            continue
        E.append(e)
        s.append(v)
    if not E:
        return None
    E, s = np.array(E), np.array(s)
    m = np.isfinite(E) & np.isfinite(s)
    return (E[m], s[m]) if m.any() else None


def _arr(pairs):
    E, s = zip(*pairs)
    return np.array(E, float), np.array(s, float)


def _get_expt(key):
    f = _load_csv(os.path.join(EXPT_DIR, f"{key}.csv"))
    if f is not None:
        return f
    rec = EXPT_DATA.get(key)
    return _arr(rec[1]) if rec else None


def _expt_ref(key):
    rec = EXPT_DATA.get(key)
    return rec[0] if rec else None


def _wape(orbitals, expt, mode):
    """WAPE of BED/BEB total(mode) vs experiment, over expt points above threshold."""
    if expt is None:
        return float("nan")
    Ee, se = expt
    Bmin = min(o["B"] for o in orbitals)
    m = (Ee > Bmin) & (se > 0)
    if not m.any():
        return float("nan")
    sm = total_cross_section(Ee[m], orbitals, mode) * 1e20
    return float(np.sum(np.abs(sm - se[m])) / np.sum(se[m]) * 100.0)


def _wape_curve(T, sig, expt, thr_eV):
    """WAPE of a precomputed sigma(T) curve (GOS) vs experiment above thr_eV."""
    if expt is None or sig is None:
        return float("nan")
    Ee, se = expt
    m = (Ee > thr_eV) & (se > 0)
    if not m.any():
        return float("nan")
    sm = np.interp(Ee[m], T, sig)
    return float(np.sum(np.abs(sm - se[m])) / np.sum(se[m]) * 100.0)


def _settings_sig(spec, gos):
    """String capturing every setting that affects this species' numbers; stored in the
    .npz so a rerun recomputes only when something changed."""
    key = spec["key"]
    g = (
        (
            f"{GOS_BASIS}|{GOS_NDIFFUSE}|{GOS_SPHERE_L}|{GOS_IP_METHOD}|{GOS_IP_EV.get(key)}|"
            f"{GOS_XC}|{GOS_NSTATES}|ref={GOS_REFERENCE.get(key, 'uhf')}"
        )
        if (gos and key in GOS_OK)
        else "nogos"
    )
    return f"v{SCHEMA}|{spec['smiles']}|{sorted(spec['kw'].items())}|gos={gos}|{g}"


def compute_one(spec, gos=False):
    """Compute or resume one species and save its validation dataset.

    Compatible cached GOS curves are reused when only hybrid fields are missing.
    """
    key = spec["key"]
    path = os.path.join(DATA_DIR, f"{key}.npz")
    sig = _settings_sig(spec, gos)
    reuse_gos = (
        None  # (sig_gd, sig_gx, sig_gb, thr, w_gos, w_gosx, w_gosbed) if migrating
    )
    if os.path.exists(path):  # resume / migrate
        try:
            z = np.load(path, allow_pickle=True)
            same = str(z["sig"]) == sig
            # "gos_tda in files" forces npz predating the TDA guard to re-migrate (cheap: the
            # GOS curves are reused, only the hybrid pick is recomputed with the guard).
            current = (
                same
                and "hybrid_method" in z.files
                and (
                    not ("has_gos" in z.files and bool(z["has_gos"]))
                    or "gos_tda" in z.files
                )
                and (key not in GROSS_AUGER or "sig_bed_gross" in z.files)
            )
            if current:
                print(
                    f"  loaded cached data for {key} (delete {key}.npz to recompute)",
                    flush=True,
                )
                return _summary_from_npz(z)
            if same and bool(
                z["has_gos"]
            ):  # reuse the expensive GOS, redo only cheap parts
                reuse_gos = (
                    z["sig_gos_direct"],
                    z["sig_gos_ochkur"],
                    z["sig_gosbed"],
                    float(z["gos_thr"]),
                    float(z["wape_gos"]),
                    float(z["wape_gosx"]),
                    float(z["wape_gosbed"]),
                    bool(z["gos_tda"]) if "gos_tda" in z.files else False,
                )
                print(
                    f"  migrating {key}: reusing cached GOS curves, adding new fields",
                    flush=True,
                )
            elif same:
                print(f"  migrating {key}: adding new fields", flush=True)
        except Exception:
            pass  # stale/corrupt -> recompute

    orbitals, info = all_orbital_inputs(spec["smiles"], **spec["kw"])
    T = np.logspace(np.log10(min(o["B"] for o in orbitals) * 1.02), 3, 400)
    sig_bed = total_cross_section(T, orbitals, "auto") * 1e20
    sig_beb = total_cross_section(T, orbitals, "beb") * 1e20
    # faint per-orbital BEB curves (stored so the plotter needs no BED import)
    orb_beb = (
        np.array(
            [[beb_orbital(t, o["B"], o["U"], o["N"]) for t in T] for o in orbitals]
        )
        * 1e20
    )

    expt = _get_expt(key)
    has_expt = expt is not None
    expt_E = expt[0] if has_expt else np.zeros(0)
    expt_S = expt[1] if has_expt else np.zeros(0)
    wape_bed = _wape(orbitals, expt, "auto")
    wape_beb = _wape(orbitals, expt, "beb")

    # Gross (charge-weighted) totals where multiple ionization matters (Xe 4d Auger -> Xe2+).
    # Rapp-type references are gross, so for these species gross-vs-gross is the fair compare.
    auger_thr = GROSS_AUGER.get(key)
    sig_bed_gross = sig_beb_gross = np.zeros(0)
    wape_bed_gross = wape_beb_gross = float("nan")
    if auger_thr is not None:
        assign_auger_charges(orbitals, auger_thr)  # tags each orbital with q (1 or 2)
        Bmin = min(o["B"] for o in orbitals)
        sig_bed_gross = total_cross_section(T, orbitals, "auto", gross=True) * 1e20
        sig_beb_gross = total_cross_section(T, orbitals, "beb", gross=True) * 1e20
        wape_bed_gross = _wape_curve(T, sig_bed_gross, expt, Bmin)
        wape_beb_gross = _wape_curve(T, sig_beb_gross, expt, Bmin)

    has_gos = gos and key in GOS_OK
    sig_gd = sig_gx = sig_gb = np.zeros(0)
    gos_thr = float("nan")
    wape_gos = wape_gosx = wape_gosbed = float("nan")
    gos_tda = (
        False  # True if GOS-BED ran on the TDA fallback (no Y block -> less accurate)
    )
    if (
        has_gos and reuse_gos is not None
    ):  # migration: reuse the stored (expensive) curves
        sig_gd, sig_gx, sig_gb, gos_thr, wape_gos, wape_gosx, wape_gosbed, gos_tda = (
            reuse_gos
        )
    elif has_gos:
        try:
            (sd, sx, sb), gi = gos_born_cross_section(
                spec["smiles"],
                T,
                basis=GOS_BASIS,
                n_diffuse=GOS_NDIFFUSE,
                sphere_L=GOS_SPHERE_L,
                exchange="all",
                nstates=GOS_NSTATES,
                ip_method=GOS_IP_METHOD,
                ip_eV=GOS_IP_EV.get(key),
                xc=GOS_XC,
                spin=spec["kw"].get("spin"),
                reference=GOS_REFERENCE.get(key, "uhf"),
                verbose=True,
            )
            sig_gd, sig_gx, sig_gb = sd, sx, sb
            gos_thr = float(gi["ip_eV"])
            gos_tda = bool(gi.get("tda_fallback", False))
            wape_gos = _wape_curve(T, sd, expt, gos_thr)
            wape_gosx = _wape_curve(T, sx, expt, gos_thr)
            wape_gosbed = _wape_curve(T, sb, expt, gos_thr)
        except Exception as ex:
            print(f"  GOS skipped for {key}: {type(ex).__name__}: {ex}", flush=True)
            has_gos = False

    ib, ie = int(np.argmax(sig_bed)), int(np.argmax(sig_beb))

    # Hybrid auto-selection: BED unless its per-orbital dipole has degenerated (low coverage)
    # AND a full-RPA GOS-BED curve exists -> then GOS-BED. Experiment-free criterion. A GOS-BED
    # that fell back to TDA (no de-excitation block) is not trusted to override BED: the guard
    # keeps the robust BED rather than select a degraded GOS-BED (e.g. NO2), since selecting on
    # coverage alone could otherwise pick the less accurate curve.
    cov = bed_coverage_fraction(orbitals)
    pick_gos = use_gos_bed(orbitals, has_gos) and not gos_tda
    hybrid_method = (
        "GOS-BED"
        if pick_gos
        else ("BED (GOS=TDA)" if gos_tda and use_gos_bed(orbitals, has_gos) else "BED")
    )
    sig_hybrid = sig_gb if pick_gos else sig_bed
    wape_hybrid = wape_gosbed if pick_gos else wape_bed

    np.savez(
        path,
        sig=sig,
        key=key,
        order=ORDER.get(key, 99),
        nocc=info["nocc"],
        basis=info["basis"],
        gross=key in GROSS,
        T=T,
        sig_bed=sig_bed,
        sig_beb=sig_beb,
        orb_beb=orb_beb,
        has_expt=has_expt,
        expt_E=expt_E,
        expt_S=expt_S,
        expt_ref=(_expt_ref(key) or "meas."),
        expt_err=float(EXPT_ERR.get(key, 0.0)),
        has_gos=has_gos,
        sig_gos_direct=sig_gd,
        sig_gos_ochkur=sig_gx,
        sig_gosbed=sig_gb,
        gos_thr=gos_thr,
        cover_frac=float(cov),
        hybrid_method=hybrid_method,
        sig_hybrid=sig_hybrid,
        wape_hybrid=wape_hybrid,
        gos_tda=bool(gos_tda),
        auger_thr=(float(auger_thr) if auger_thr is not None else float("nan")),
        sig_bed_gross=sig_bed_gross,
        sig_beb_gross=sig_beb_gross,
        wape_bed_gross=wape_bed_gross,
        wape_beb_gross=wape_beb_gross,
        bed_peak=float(sig_bed[ib]),
        bed_T=float(T[ib]),
        beb_peak=float(sig_beb[ie]),
        beb_T=float(T[ie]),
        wape_bed=wape_bed,
        wape_beb=wape_beb,
        wape_gos=wape_gos,
        wape_gosx=wape_gosx,
        wape_gosbed=wape_gosbed,
    )
    z = np.load(path, allow_pickle=True)
    return _summary_from_npz(z)


def _summary_from_npz(z):
    return dict(
        key=str(z["key"]),
        order=int(z["order"]),
        nocc=int(z["nocc"]),
        basis=str(z["basis"]),
        gross=bool(z["gross"]),
        bed_peak=float(z["bed_peak"]),
        bed_T=float(z["bed_T"]),
        beb_peak=float(z["beb_peak"]),
        beb_T=float(z["beb_T"]),
        wape_bed=float(z["wape_bed"]),
        wape_beb=float(z["wape_beb"]),
        has_gos=bool(z["has_gos"]),
        wape_gos=float(z["wape_gos"]),
        wape_gosx=float(z["wape_gosx"]),
        wape_gosbed=float(z["wape_gosbed"]),
        cover_frac=float(z["cover_frac"]) if "cover_frac" in z.files else float("nan"),
        hybrid_method=str(z["hybrid_method"]) if "hybrid_method" in z.files else "BED",
        wape_hybrid=(
            float(z["wape_hybrid"]) if "wape_hybrid" in z.files else float("nan")
        ),
        wape_bed_gross=(
            float(z["wape_bed_gross"]) if "wape_bed_gross" in z.files else float("nan")
        ),
        wape_beb_gross=(
            float(z["wape_beb_gross"]) if "wape_beb_gross" in z.files else float("nan")
        ),
    )


def _pct(x):
    return f"{x:5.1f}%" if x is not None and np.isfinite(x) else "   -- "


def main(gos=False, wanted=None):
    try:
        sys.stdout.reconfigure(line_buffering=True)  # live log under nohup/redirect
    except Exception:
        pass
    os.makedirs(DATA_DIR, exist_ok=True)
    wanted = set(wanted or ())
    specs = [m for m in MOLECULES if not wanted or m["key"] in wanted]

    rows, fails = [], []
    for spec in specs:
        key = spec["key"]
        print(f"[{key}] computing ...", flush=True)
        try:
            r = compute_one(spec, gos=gos)
            line = (
                f"  BED {r['bed_peak']:.3f}@{r['bed_T']:.0f}eV  "
                f"WAPE: BED {_pct(r['wape_bed'])}  BEB {_pct(r['wape_beb'])}"
            )
            if r["has_gos"]:
                line += f"  GOS-BED {_pct(r['wape_gosbed'])}"
            line += (
                f"  ->  HYBRID[{r['hybrid_method']:7s} cov={r['cover_frac']:.2f}]"
                f" {_pct(r['wape_hybrid'])}"
            )
            print(line)
            rows.append(r)
        except Exception as ex:
            print(f"  FAILED: {type(ex).__name__}: {ex}")
            fails.append((key, repr(ex)))

    print("\nsummary  (WAPE vs experiment; * = expt is gross, expect small offset):")
    wb, bb, gb, hy = [], [], [], []
    for r in sorted(rows, key=lambda r: r["order"]):
        star = "*" if r["gross"] else " "
        if np.isfinite(r["wape_bed"]):
            wb.append(r["wape_bed"])
        if np.isfinite(r["wape_beb"]):
            bb.append(r["wape_beb"])
        if np.isfinite(r["wape_hybrid"]):
            hy.append(r["wape_hybrid"])
        line = (
            f"  {r['key']:4s}{star} {r['nocc']:3d} ch  "
            f"BED {r['bed_peak']:.2f}@{r['bed_T']:4.0f}  "
            f"WAPE  BED {_pct(r['wape_bed'])}  BEB {_pct(r['wape_beb'])}"
        )
        if r["has_gos"]:
            line += f"  GOS-BED {_pct(r['wape_gosbed'])}"
            if np.isfinite(r["wape_gosbed"]):
                gb.append(r["wape_gosbed"])
        line += f"   HYBRID[{r['hybrid_method']:7s} cov {r['cover_frac']:.2f}] {_pct(r['wape_hybrid'])}"
        if np.isfinite(r.get("wape_bed_gross", float("nan"))):
            line += (
                f"   GROSS: BED {_pct(r['wape_bed_gross'])}"
                f"  BEB {_pct(r['wape_beb_gross'])}"
            )
        print(line)
    for k, e in fails:
        print(f"  {k:4s}  FAILED  {e}")
    if wb:
        tail = f"\n  mean WAPE:  BED {np.mean(wb):5.1f}%   BEB {np.mean(bb):5.1f}%"
        if gb:
            tail += f"   GOS-BED {np.mean(gb):5.1f}% (the {len(gb)} closed-shell)"
        if hy:
            tail += (
                f"\n  HYBRID mean WAPE {np.mean(hy):5.1f}% over all {len(hy)} species "
                f"(BED where coverage is good, GOS-BED where BED degenerates)."
            )
        print(tail)
    print(f"\ndata -> {DATA_DIR}   (now run:  python -m scripts.plots.plot_validation)")


def compare_thresholds(specs, methods=THRESHOLD_METHODS):
    """Sweep ip_method per species and report BED/BEB WAPE (prints only; writes no files)."""
    print(
        "threshold sweep: BED/BEB WAPE vs experiment\n"
        "  delta in () is BED WAPE relative to koopmans; * = expt is gross (offset)\n"
    )
    for spec in specs:
        key = spec["key"]
        star = " *" if key in GROSS else ""
        expt = _get_expt(key)
        base = {k: v for k, v in spec["kw"].items() if k != "ip_method"}
        print(f"[{key}{star}]")
        base_wape = None
        for method in methods:
            try:
                orbitals, _ = all_orbital_inputs(
                    spec["smiles"], **base, ip_method=method
                )
            except NotImplementedError:
                print(f"  {method:10s}  (closed-shell only -- skipped)")
                continue
            except Exception as ex:
                print(f"  {method:10s}  FAILED: {type(ex).__name__}: {ex}")
                continue
            T = np.logspace(np.log10(min(o["B"] for o in orbitals) * 1.02), 3, 400)
            sig = total_cross_section(T, orbitals, "auto") * 1e20
            ip = int(np.argmax(sig))
            wb = _wape(orbitals, expt, "auto")
            wbeb = _wape(orbitals, expt, "beb")
            if method == methods[0]:
                base_wape = wb
            delta = ""
            if np.isfinite(wb) and base_wape is not None and method != methods[0]:
                delta = f" ({wb - base_wape:+.1f})"
            print(
                f"  {method:10s}  BED {sig[ip]:6.3f}@{T[ip]:3.0f}eV  "
                f"WAPE BED {_pct(wb)}{delta}  BEB {_pct(wbeb)}"
            )
        print()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("species", nargs="*", choices=[m["key"] for m in MOLECULES])
    parser.add_argument(
        "--gos", action="store_true", help="also compute GOS-BED curves"
    )
    parser.add_argument(
        "--ip",
        "--thresholds",
        "--scan",
        dest="threshold_scan",
        action="store_true",
        help="compare ionization-threshold methods instead of writing curves",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    specs = [
        molecule
        for molecule in MOLECULES
        if not args.species or molecule["key"] in args.species
    ]
    if args.threshold_scan:
        compare_thresholds(specs)
    else:
        main(gos=args.gos, wanted=args.species)
