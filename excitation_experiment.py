"""Evaluated excitation curves used to validate ``excitation.py``.

Energies are in eV and cross sections in A^2. Data come from JPCRD reviews for H2O, CO, NO/N2O, and NH3. Some recommended curves are BEf-scaled; the NO tables contain only the reported vibrational bands.
"""

import numpy as np

_CM2_18 = 1e-2  # 1e-18 cm^2 -> A^2
_CM2_16 = 1.0  # 1e-16 cm^2 -> A^2


def _ch(name, W_eV, allowed, E, sigma, scale):
    return dict(
        name=name,
        W_eV=W_eV,
        allowed=allowed,
        E=np.asarray(E, float),
        sigma=np.asarray(sigma, float) * scale,
    )


EXPERIMENT = {
    # ------------------------------------------------------------------ H2O (Song 2021, T9)
    "H2O": dict(
        source="Song et al., JPCRD 50, 023103 (2021), Table 9",
        channels=[
            _ch(
                "A~1B1",
                7.49,
                True,
                [
                    9.0,
                    10.0,
                    12.0,
                    15.0,
                    21.9,
                    24.8,
                    28.1,
                    31.5,
                    35.8,
                    40.6,
                    41.8,
                    47.4,
                    56.1,
                    65.4,
                    77.3,
                    87.5,
                    100.7,
                    113.1,
                    134.1,
                    160.1,
                    184.4,
                    232.3,
                    266.2,
                    360.4,
                    459.9,
                    572.0,
                    638.7,
                    756.5,
                    877.9,
                    977.7,
                ],
                [
                    18.02,
                    16.21,
                    15.80,
                    16.35,
                    12.50,
                    12.87,
                    13.19,
                    13.31,
                    13.31,
                    13.11,
                    13.04,
                    12.78,
                    12.31,
                    11.83,
                    11.04,
                    10.51,
                    9.73,
                    9.29,
                    8.50,
                    7.64,
                    7.03,
                    6.06,
                    5.52,
                    4.51,
                    3.75,
                    3.21,
                    2.96,
                    2.61,
                    2.33,
                    2.12,
                ],
                _CM2_18,
            ),
        ],
    ),
    # ------------------------------------------------------------- CO (Itikawa 2015, T9-11)
    "CO": dict(
        source="Itikawa, JPCRD 44, 013105 (2015), Tables 9-11",
        channels=[
            _ch(
                "A1Pi",
                8.024,
                True,
                [
                    9,
                    10,
                    12,
                    14,
                    16,
                    18,
                    20,
                    25,
                    30,
                    35,
                    40,
                    45,
                    50,
                    70,
                    100,
                    200,
                    500,
                    1000,
                ],
                [
                    0.2029,
                    0.3369,
                    0.4607,
                    0.5242,
                    0.5613,
                    0.5835,
                    0.5964,
                    0.6063,
                    0.5999,
                    0.5863,
                    0.5696,
                    0.5518,
                    0.5339,
                    0.4681,
                    0.3926,
                    0.2574,
                    0.1325,
                    0.0766,
                ],
                _CM2_16,
            ),
            _ch(
                "B1Sigma+",
                10.777,
                True,
                [
                    11.5,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    19,
                    20,
                    25,
                    30,
                    35,
                    40,
                    45,
                    50,
                    55,
                    60,
                    65,
                    70,
                    80,
                    90,
                    100,
                    150,
                    200,
                    300,
                    400,
                    500,
                    700,
                    900,
                    1000,
                ],
                [
                    0.01789,
                    0.02670,
                    0.03850,
                    0.04529,
                    0.04908,
                    0.05104,
                    0.05189,
                    0.05205,
                    0.05179,
                    0.05130,
                    0.04783,
                    0.04484,
                    0.04262,
                    0.04086,
                    0.03936,
                    0.03797,
                    0.03663,
                    0.03533,
                    0.03407,
                    0.03286,
                    0.03058,
                    0.02857,
                    0.02685,
                    0.02161,
                    0.01913,
                    0.01568,
                    0.01290,
                    0.01081,
                    0.008122,
                    0.006525,
                    0.005950,
                ],
                _CM2_16,
            ),
            _ch(
                "C1Sigma+",
                11.396,
                True,
                [
                    11.5,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    19,
                    20,
                    25,
                    30,
                    35,
                    40,
                    45,
                    50,
                    55,
                    60,
                    65,
                    70,
                    80,
                    90,
                    100,
                    150,
                    200,
                    300,
                    400,
                    500,
                    700,
                    900,
                    1000,
                ],
                [
                    0.00072,
                    0.00265,
                    0.00689,
                    0.01151,
                    0.01624,
                    0.02092,
                    0.02545,
                    0.02980,
                    0.03394,
                    0.03785,
                    0.05412,
                    0.06574,
                    0.07394,
                    0.07967,
                    0.08364,
                    0.08632,
                    0.08806,
                    0.08911,
                    0.08964,
                    0.08978,
                    0.08925,
                    0.08803,
                    0.08643,
                    0.07699,
                    0.06846,
                    0.05587,
                    0.04737,
                    0.04127,
                    0.03310,
                    0.02783,
                    0.02583,
                ],
                _CM2_16,
            ),
            _ch(
                "E1Pi",
                11.524,
                True,
                [
                    11.7,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    19,
                    20,
                    25,
                    30,
                    35,
                    40,
                    45,
                    50,
                    55,
                    60,
                    65,
                    70,
                    80,
                    90,
                    100,
                    150,
                    200,
                    300,
                    400,
                    500,
                    700,
                    900,
                    1000,
                ],
                [
                    0.00974,
                    0.01539,
                    0.02423,
                    0.02856,
                    0.03126,
                    0.03319,
                    0.03472,
                    0.03603,
                    0.03719,
                    0.03827,
                    0.04283,
                    0.04637,
                    0.04900,
                    0.05087,
                    0.05213,
                    0.05293,
                    0.05337,
                    0.05354,
                    0.05351,
                    0.05332,
                    0.05261,
                    0.05164,
                    0.05052,
                    0.04464,
                    0.03966,
                    0.03234,
                    0.02757,
                    0.02406,
                    0.01969,
                    0.01667,
                    0.01553,
                ],
                _CM2_16,
            ),
            # spin-forbidden states (Itikawa 2015 Tables 6-8) -- compared against the model's
            # Ochkur-Rudge triplet channels, never part of the dipole-allowed sum
            _ch(
                "a3Pi (triplet)",
                6.006,
                False,
                [6.01, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 12.5, 15, 20, 30],
                [
                    0,
                    0.355,
                    0.595,
                    0.76,
                    0.915,
                    1.13,
                    1.19,
                    1.11,
                    0.417,
                    0.285,
                    0.188,
                    0.113,
                ],
                _CM2_16,
            ),
            _ch(
                "a'3Sigma+ (triplet)",
                6.863,
                False,
                [6.863, 8, 8.5, 9, 9.5, 10, 10.5, 11, 12.5, 15, 20, 30],
                [
                    0,
                    0.02,
                    0.055,
                    0.12,
                    0.155,
                    0.145,
                    0.132,
                    0.131,
                    0.125,
                    0.131,
                    0.0766,
                    0.056,
                ],
                _CM2_16,
            ),
            _ch(
                "b3Sigma+ (triplet)",
                10.399,
                False,
                [10.399, 10.64, 11, 11.5, 12, 12.5, 13, 13.5, 14, 15, 16, 17],
                [
                    0,
                    0.082,
                    0.047,
                    0.033,
                    0.030,
                    0.028,
                    0.027,
                    0.026,
                    0.0251,
                    0.0242,
                    0.0242,
                    0.0249,
                ],
                _CM2_16,
            ),
        ],
    ),
    # ------------------------------------------------------- NO (Song NxOy review, Table VI)
    "NO": dict(
        source=(
            "Song et al., NO/N2O/NO2 JPCRD review, Table VI (Born effective "
            "scaling; nu'=0-3 TRUNCATED band systems)"
        ),
        channels=[
            _ch(
                "A2Sigma+",
                5.48,
                True,
                [
                    5.5,
                    6.0,
                    6.5,
                    7.0,
                    8.0,
                    9.0,
                    10,
                    12,
                    15,
                    20,
                    25,
                    30,
                    40,
                    50,
                    70,
                    100,
                    150,
                    200,
                    300,
                    400,
                    500,
                    700,
                    1000,
                ],
                [
                    0.012,
                    0.196,
                    0.679,
                    0.934,
                    1.20,
                    1.34,
                    1.43,
                    1.53,
                    1.58,
                    1.58,
                    1.53,
                    1.47,
                    1.34,
                    1.23,
                    1.04,
                    0.853,
                    0.660,
                    0.542,
                    0.404,
                    0.325,
                    0.274,
                    0.21,
                    0.157,
                ],
                _CM2_18,
            ),
            _ch(
                "C2Pi",
                6.50,
                True,
                [
                    5.5,
                    6.0,
                    6.5,
                    7.0,
                    8.0,
                    9.0,
                    10,
                    12,
                    15,
                    20,
                    25,
                    30,
                    40,
                    50,
                    70,
                    100,
                    150,
                    200,
                    300,
                    400,
                    500,
                    700,
                    1000,
                ],
                [
                    0,
                    0,
                    0.012,
                    0.591,
                    1.65,
                    1.97,
                    2.69,
                    3.31,
                    3.86,
                    4.28,
                    4.41,
                    4.39,
                    4.21,
                    3.97,
                    3.5,
                    2.96,
                    2.35,
                    1.96,
                    1.49,
                    1.21,
                    1.03,
                    0.794,
                    0.601,
                ],
                _CM2_18,
            ),
            _ch(
                "D2Sigma+",
                6.61,
                True,
                [
                    5.5,
                    6.0,
                    6.5,
                    7.0,
                    8.0,
                    9.0,
                    10,
                    12,
                    15,
                    20,
                    25,
                    30,
                    40,
                    50,
                    70,
                    100,
                    150,
                    200,
                    300,
                    400,
                    500,
                    700,
                    1000,
                ],
                [
                    0,
                    0,
                    0,
                    0.352,
                    1.12,
                    1.59,
                    1.96,
                    2.51,
                    3.06,
                    3.56,
                    3.80,
                    3.89,
                    3.87,
                    3.75,
                    3.44,
                    3.01,
                    2.49,
                    2.13,
                    1.67,
                    1.38,
                    1.18,
                    0.919,
                    0.695,
                ],
                _CM2_18,
            ),
        ],
    ),
    # ---------------------------------------------------- N2O (Song NxOy review, Table XIII)
    "N2O": dict(
        source="Song et al., NO/N2O/NO2 JPCRD review, Table XIII (BEf, +-20%)",
        channels=[
            _ch(
                "B1Delta (forbidden)",
                6.6,
                False,
                [
                    6.6,
                    7.0,
                    7.4,
                    7.8,
                    8.2,
                    8.6,
                    9.0,
                    9.4,
                    10,
                    11,
                    12,
                    15,
                    20,
                    25,
                    30,
                    40,
                    50,
                    70,
                    100,
                    150,
                    200,
                    300,
                    400,
                    500,
                    600,
                    700,
                    800,
                    900,
                    1000,
                ],
                [
                    0,
                    0.712,
                    1.48,
                    1.92,
                    2.23,
                    2.47,
                    2.66,
                    2.81,
                    2.98,
                    3.19,
                    3.31,
                    3.41,
                    3.27,
                    3.04,
                    2.82,
                    2.43,
                    2.13,
                    1.71,
                    1.32,
                    0.965,
                    0.762,
                    0.54,
                    0.42,
                    0.344,
                    0.292,
                    0.254,
                    0.225,
                    0.203,
                    0.184,
                ],
                _CM2_18,
            ),
            _ch(
                "C1Pi",
                8.5,
                True,
                [
                    6.6,
                    7.0,
                    7.4,
                    7.8,
                    8.2,
                    8.6,
                    9.0,
                    9.4,
                    10,
                    11,
                    12,
                    15,
                    20,
                    25,
                    30,
                    40,
                    50,
                    70,
                    100,
                    150,
                    200,
                    300,
                    400,
                    500,
                    600,
                    700,
                    800,
                    900,
                    1000,
                ],
                [
                    0,
                    0,
                    0,
                    0,
                    0,
                    0.636,
                    2.41,
                    3.35,
                    4.35,
                    5.57,
                    6.44,
                    8.00,
                    8.98,
                    9.18,
                    9.08,
                    8.58,
                    8.00,
                    6.96,
                    5.8,
                    4.54,
                    3.76,
                    2.82,
                    2.27,
                    1.92,
                    1.66,
                    1.47,
                    1.32,
                    1.2,
                    1.1,
                ],
                _CM2_18,
            ),
            _ch(
                "D1Sigma+",
                9.6,
                True,
                [
                    6.6,
                    7.0,
                    7.4,
                    7.8,
                    8.2,
                    8.6,
                    9.0,
                    9.4,
                    10,
                    11,
                    12,
                    15,
                    20,
                    25,
                    30,
                    40,
                    50,
                    70,
                    100,
                    150,
                    200,
                    300,
                    400,
                    500,
                    600,
                    700,
                    800,
                    900,
                    1000,
                ],
                [
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    4.79,
                    11.2,
                    16.0,
                    27.1,
                    38.5,
                    44.9,
                    48.5,
                    51.3,
                    51.5,
                    49.0,
                    44.0,
                    37.0,
                    31.8,
                    25.0,
                    20.8,
                    17.9,
                    15.7,
                    14.1,
                    12.8,
                    11.7,
                    10.8,
                ],
                _CM2_18,
            ),
        ],
    ),
    # -------------------------------------------------------------- NH3 (Itikawa 2017, T6)
    "NH3": dict(
        source="Itikawa, JPCRD 46, 043103 (2017), Table 6 (BE-scaled Born; no experiment)",
        channels=[
            _ch(
                "A~",
                6.39,
                True,
                [
                    6.5,
                    7,
                    8,
                    9,
                    10,
                    12,
                    14,
                    16,
                    18,
                    20,
                    30,
                    40,
                    50,
                    60,
                    70,
                    80,
                    100,
                    200,
                    300,
                    400,
                    500,
                ],
                [
                    0.0259,
                    0.0626,
                    0.1050,
                    0.1350,
                    0.1582,
                    0.1918,
                    0.2143,
                    0.2296,
                    0.2399,
                    0.2469,
                    0.2548,
                    0.2457,
                    0.2325,
                    0.2191,
                    0.2064,
                    0.1949,
                    0.1751,
                    0.1171,
                    0.0892,
                    0.0727,
                    0.0617,
                ],
                _CM2_16,
            ),
        ],
    ),
}

# species in the validation set with no evaluated excitation ICS, and why
UNAVAILABLE = {
    "CO2": "Itikawa 2002: DCSs only (Green et al.), no recommended integral cross section",
    "CH4": "Song 2015: all excited states dissociative; no state-resolved excitation ICS",
    "NO2": "NxOy review: R-matrix theory only, no recommended data",
    "Xe": "not covered by the uploaded references",
}


# fractional (1-sigma-ish) uncertainties as stated in the source reviews. CO singlets:
# "less than 25%"; CO b3Sig+ 20%, a3Pi/a'3Sig+ 25%; N2O Table XIII caption +-20%;
# NO Table V/VI ~30% (DCS + extrapolation); H2O A~1B1: not explicitly stated for Table 9,
# 30% nominal (typical of the underlying measurements); NH3: "cannot be estimated" -> None.
_UNC = {
    ("H2O", "A~1B1"): 0.30,
    ("CO", "A1Pi"): 0.25,
    ("CO", "B1Sigma+"): 0.25,
    ("CO", "C1Sigma+"): 0.25,
    ("CO", "E1Pi"): 0.25,
    ("CO", "a3Pi (triplet)"): 0.25,
    ("CO", "a'3Sigma+ (triplet)"): 0.25,
    ("CO", "b3Sigma+ (triplet)"): 0.20,
    ("NO", "A2Sigma+"): 0.30,
    ("NO", "C2Pi"): 0.30,
    ("NO", "D2Sigma+"): 0.30,
    ("N2O", "B1Delta (forbidden)"): 0.20,
    ("N2O", "C1Pi"): 0.20,
    ("N2O", "D1Sigma+"): 0.20,
}
for _lab, _e in EXPERIMENT.items():
    for _c in _e["channels"]:
        _c["unc"] = _UNC.get((_lab, _c["name"]))


def allowed_sum(label, with_unc=False):
    """Sum evaluated dipole-allowed channels for one species.

    The common grid ends at the shortest channel range. ``with_unc`` also returns quadrature-combined absolute uncertainty.
    """
    entry = EXPERIMENT.get(label)
    if entry is None:
        return None
    chs = [c for c in entry["channels"] if c["allowed"]]
    if not chs:
        return None
    Emax = min(c["E"].max() for c in chs)
    E = np.unique(np.concatenate([c["E"] for c in chs]))
    E = E[E <= Emax]
    S = np.zeros_like(E)
    V = np.zeros_like(E)
    for c in chs:
        s = np.interp(E, c["E"], c["sigma"], left=0.0)
        S += s
        if c.get("unc"):
            V += (c["unc"] * s) ** 2
    if with_unc:
        return E, S, (np.sqrt(V) if V.any() else None)
    return E, S


def wape(T_model, sigma_model, label, emin=None):
    """Weighted absolute percentage error (%) of the model against the summed dipole-allowed
    evaluated data, on the experimental grid restricted to the model's T range (and >= emin).
    Returns (wape_percent, n_points) or None if no data."""
    ref = allowed_sum(label)
    if ref is None:
        return None
    E, S = ref
    m = (E >= T_model.min()) & (E <= T_model.max()) & (S > 0)
    if emin is not None:
        m &= E >= emin
    if not np.any(m):
        return None
    mod = np.interp(E[m], T_model, sigma_model)
    return 100.0 * np.sum(np.abs(mod - S[m])) / np.sum(S[m]), int(m.sum())


def save_experiment_csv(label, path):
    """Write the per-channel evaluated data (A^2) for `label` to CSV on the union grid.
    Column names carry the state and threshold; forbidden channels are marked."""
    entry = EXPERIMENT[label]
    E = np.unique(np.concatenate([c["E"] for c in entry["channels"]]))
    cols, names = [E], ["E_eV"]
    for c in entry["channels"]:
        s = np.interp(E, c["E"], c["sigma"], left=0.0, right=np.nan)
        s[E > c["E"].max()] = np.nan
        cols.append(s)
        tag = "" if c["allowed"] else "_FORBIDDEN"
        names.append(f"{c['name'].replace(' ', '')}{tag}_A2")
    ref = allowed_sum(label)
    if ref is not None:
        s = np.interp(E, ref[0], ref[1], left=0.0, right=np.nan)
        s[E > ref[0].max()] = np.nan
        cols.append(s)
        names.append("allowed_sum_A2")
    np.savetxt(
        path,
        np.column_stack(cols),
        delimiter=",",
        header=",".join(names),
        comments="",
        fmt="%.6g",
    )
    return path


# ------------------------------------------------------------------ state-matched comparison
def _grouped_model_channels(transitions, tol=0.01):
    """Merge genuinely degenerate model channels and sum their strength.

    A dominant-hole check prevents nearby but distinct states from merging.
    """
    from excitation import degenerate_groups

    has_B = transitions and len(transitions[0]) == 3
    if not transitions:
        return []
    Ws = [t[0] for t in transitions]
    Bs = [t[2] for t in transitions] if has_B else None
    out = []
    for g in degenerate_groups(Ws, tol=tol, Bs=Bs):
        W = float(np.mean([transitions[i][0] for i in g]))
        f = float(sum(transitions[i][1] for i in g))
        if has_B:
            fw = [transitions[i][1] for i in g]
            B = (
                float(np.average([transitions[i][2] for i in g], weights=fw))
                if sum(fw) > 0
                else float(transitions[g[0]][2])
            )
            out.append((W, f, B))
        else:
            out.append((W, f))
    return out


F_EXPT = {
    # Reference oscillator strengths used both for state assignment and Kim BEf rescaling.
    # Most are literature optical/GOS values. CO E1Pi is tail-refined from the 0.068 optical
    # value (within the source's 25% uncertainty). NO values are effective strengths fitted
    # to the review's explicitly nu'=0-3-truncated band systems, not full-band OOS values.
    ("H2O", "A~1B1"): 0.054,
    ("CO", "A1Pi"): 0.176,
    ("CO", "B1Sigma+"): 0.008,
    ("CO", "C1Sigma+"): 0.124,
    ("CO", "E1Pi"): 0.07699,
    ("NO", "A2Sigma+"): 0.001591,
    ("NO", "C2Pi"): 0.013416,
    ("NO", "D2Sigma+"): 0.014711,
    ("N2O", "C1Pi"): 0.026,
    ("N2O", "D1Sigma+"): 0.375,
    ("NH3", "A~"): 0.088,
}


def f_overrides(label):
    """``[(W_expt_eV, f_reference, state_name), ...]`` for dipole-allowed states with
    a reference strength in F_EXPT. State names let excitation.solve assign close channels
    using degeneracy and polarization as well as energy/intensity. Returns None when no
    reference is available."""
    entry = EXPERIMENT.get(label)
    if entry is None:
        return None
    out = [
        (c["W_eV"], F_EXPT[(label, c["name"])], c["name"])
        for c in entry["channels"]
        if c["allowed"] and (label, c["name"]) in F_EXPT
    ]
    return out or None


def _expected_degeneracy(name):
    """Infer linear-molecule spatial degeneracy from an evaluated state label."""
    for lam in ("Pi", "Delta", "Phi"):
        if lam in name:
            return 2
    if "Sigma" in name:
        return 1
    return None


def _group_pol_cos2(dipoles, idx, axis):
    """Return the fraction of a channel group's dipole intensity along ``axis``."""
    if not dipoles:
        return None
    ax = np.asarray(axis, float)
    ax = ax / np.linalg.norm(ax)
    par, tot = 0.0, 0.0
    for i in idx:
        if i >= len(dipoles) or dipoles[i] is None:
            return None
        d = np.asarray(dipoles[i], float).ravel()[:3]
        par += float(np.dot(d, ax)) ** 2
        tot += float(np.dot(d, d))
    if tot < 1e-12:
        return None
    return par / tot


def state_matched(
    label,
    transitions,
    IP_eV,
    dW_max=2.0,
    w_E=0.5,
    w_f=1.0,
    unmatched_cost=1.2,
    curves=None,
    T_eV=None,
    dipoles=None,
    axis=(0.0, 0.0, 1.0),
    w_sym=0.3,
    w_pol=0.5,
):
    """Match evaluated dipole states to model channel groups.

    The Hungarian assignment scores energy, strength, degeneracy, and polarization when available. Unmatched states retain empty model fields; optional model curves are used for peak and WAPE metrics.
    """
    entry = EXPERIMENT.get(label)
    if entry is None or not transitions:
        return []
    from excitation import _bef, degenerate_groups, assign_optimal

    # group degenerate roots, tracking member indices so actual curves can be summed
    Ws = [t[0] for t in transitions]
    Bs = [t[2] if len(t) == 3 else None for t in transitions]
    g_idx = degenerate_groups(Ws, Bs=Bs if any(Bs) else None)
    cand = []
    for idx in g_idx:
        Wm = float(np.mean([transitions[i][0] for i in idx]))
        fm = float(sum(transitions[i][1] for i in idx))
        cand.append((Wm, fm, idx))
    states = [c for c in entry["channels"] if c["allowed"]]
    curve_cache = {}

    def _group_curve(idx):
        if curves is None or T_eV is None:
            return None
        key = tuple(idx)
        if key not in curve_cache:
            curve_cache[key] = np.sum([curves[i] for i in idx], axis=0)
        return curve_cache[key]

    def _cost(c, W, f, B, idx):
        dW = abs(W - c["W_eV"])
        if dW > dW_max:
            return None
        fe = F_EXPT.get((label, c["name"]))
        if fe:
            inten = abs(np.log10(f / fe))
        else:  # no literature f: compare peak heights
            m = c["sigma"] > 0
            curve = _group_curve(idx)
            if curve is not None and np.any(m):
                pk = float(np.interp(c["E"][m], T_eV, curve).max())
            else:
                pk = float(_bef(c["E"][m], W, f, B).max()) if np.any(m) else 0.0
            inten = abs(np.log10(max(pk, 1e-12) / c["sigma"].max()))
        cost = w_E * dW + w_f * inten
        n_exp = _expected_degeneracy(c["name"])
        if n_exp is not None:  # degeneracy-pattern term
            cost += w_sym * (0.0 if len(idx) == n_exp else 1.0)
            cos2 = _group_pol_cos2(dipoles, idx, axis)
            if cos2 is not None:  # polarization term (Sigma para, Pi perp)
                cost += w_pol * ((1.0 - cos2) if "Sigma" in c["name"] else cos2)
        return cost

    def _group_B(idx):
        t = transitions[idx[0]]
        return t[2] if len(t) == 3 else IP_eV

    cand = [(W, f, _group_B(idx), idx) for (W, f, idx) in cand]
    C = [[_cost(c, W, f, B, idx) for (W, f, B, idx) in cand] for c in states]
    best_asn = assign_optimal(C, len(cand), unmatched_cost)

    out = []
    for c, j in zip(states, best_asn):
        if j is None:
            out.append(
                dict(
                    state=c["name"],
                    W_expt=c["W_eV"],
                    W_model=None,
                    f_model=None,
                    peak_expt=float(c["sigma"].max()),
                    peak_model=None,
                    wape=None,
                    n=0,
                )
            )
            continue
        W, f, B, idx = cand[j]
        m = c["sigma"] > 0
        group_curve = _group_curve(idx)
        if group_curve is not None:
            mod = np.interp(c["E"][m], T_eV, group_curve)
        else:
            mod = _bef(c["E"][m], W, f, B)
        out.append(
            dict(
                state=c["name"],
                W_expt=c["W_eV"],
                W_model=W,
                f_model=f,
                peak_expt=float(c["sigma"].max()),
                peak_model=float(mod.max()),
                wape=100.0
                * np.sum(np.abs(mod - c["sigma"][m]))
                / np.sum(c["sigma"][m]),
                n=int(m.sum()),
            )
        )
    return out


def triplet_matched(label, triplets, T_eV, dW_max=1.2, tag="(triplet)", w_sym=0.3):
    """Match evaluated triplet states to degenerate model groups.

    The assignment uses energy and degeneracy. First-order exchange often underestimates valence-triplet peaks, so the comparison emphasizes thresholds, state manifolds, and high-energy behavior.
    """
    entry = EXPERIMENT.get(label)
    if entry is None or not triplets:
        return []
    from excitation import degenerate_groups, assign_optimal

    # merge degenerate components (hole-aware when the channel dicts carry B_eV)
    tl = sorted(triplets, key=lambda t: t["W_eV"])
    Ws = [t["W_eV"] for t in tl]
    Bs = [t.get("B_eV") for t in tl]
    groups = []
    for g in degenerate_groups(Ws, Bs=Bs if any(Bs) else None):
        groups.append(
            dict(
                W_eV=float(np.mean([Ws[i] for i in g])),
                sigma=np.sum([tl[i]["sigma"] for i in g], axis=0),
                n_roots=len(g),
            )
        )
    refs = [c for c in entry["channels"] if tag in c["name"]]

    def _cost(c, g):
        dW = abs(g["W_eV"] - c["W_eV"])
        if dW > dW_max:
            return None
        n_exp = _expected_degeneracy(c["name"])
        sym = 0.0 if n_exp is None or g["n_roots"] == n_exp else 1.0
        return dW + w_sym * sym

    C = [[_cost(c, g) for g in groups] for c in refs]
    asn = assign_optimal(C, len(groups), unmatched_cost=dW_max)
    out = []
    for c, i in zip(refs, asn):
        if i is None:
            out.append(
                dict(
                    state=c["name"],
                    W_expt=c["W_eV"],
                    W_model=None,
                    peak_expt=float(c["sigma"].max()),
                    peak_model=None,
                    wape=None,
                    n=0,
                )
            )
            continue
        g = groups[i]
        m = c["sigma"] > 0
        mod = np.interp(c["E"][m], T_eV, g["sigma"])
        out.append(
            dict(
                state=c["name"],
                W_expt=c["W_eV"],
                W_model=g["W_eV"],
                peak_expt=float(c["sigma"].max()),
                peak_model=float(mod.max()),
                wape=100.0
                * np.sum(np.abs(mod - c["sigma"][m]))
                / np.sum(c["sigma"][m]),
                n=int(m.sum()),
            )
        )
    return out
