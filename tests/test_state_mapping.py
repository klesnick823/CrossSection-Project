"""Synthetic tests for excitation degeneracy, assignment, and state matching."""

import time

import numpy as np

import excitation_experiment as xdata
from excitation import _apply_f_override, assign_optimal, degenerate_groups


# ------------------------------------------------------------------ degenerate_groups
def test_merges_noise_level_degenerate_pair():
    g = degenerate_groups([8.21507567, 8.2150794, 9.0])
    assert [len(x) for x in g] == [2, 1]


def test_keeps_25mev_apart_xe_manifolds_separate():
    # Xe failure mode of the old 0.05 eV chained merge: the 10.669/10.694 eV manifolds
    # (25 meV apart) must stay distinct groups.
    Ws = [10.66920482] * 5 + [10.69424312] * 7
    g = degenerate_groups(Ws)
    assert sorted(len(x) for x in g) == [5, 7]


def test_splits_coincident_states_with_different_holes():
    g = degenerate_groups([10.400, 10.405], Bs=[14.0, 17.5])
    assert len(g) == 2


def test_merges_close_states_with_same_hole():
    g = degenerate_groups([10.400, 10.405], Bs=[14.0, 14.05])
    assert len(g) == 1


def test_no_chaining_drift_across_staircase():
    g = degenerate_groups([8.000, 8.008, 8.016, 8.024])
    assert len(g) >= 2


# ------------------------------------------------------------------ assign_optimal
def _brute(cost_rows, n_cand, unmatched_cost):
    from itertools import product

    n = len(cost_rows)
    best = None
    for asn in product(*[list(range(n_cand)) + [None] for _ in range(n)]):
        used = [j for j in asn if j is not None]
        if len(used) != len(set(used)):
            continue
        tot, ok = 0.0, True
        for i, j in enumerate(asn):
            if j is None:
                tot += unmatched_cost
            else:
                c = cost_rows[i][j]
                if c is None:
                    ok = False
                    break
                tot += c
        if ok and (best is None or tot < best):
            best = tot
    return best


def _total(asn, rows, uc):
    return sum(uc if j is None else rows[i][j] for i, j in enumerate(asn))


def test_hungarian_matches_brute_force_on_random_instances():
    rng = np.random.default_rng(7)
    for _ in range(200):
        n_ref, n_cand = rng.integers(1, 5), rng.integers(1, 6)
        rows = [
            [
                (None if rng.random() < 0.3 else float(rng.random() * 3))
                for _ in range(n_cand)
            ]
            for _ in range(n_ref)
        ]
        uc = float(rng.random() * 2)
        asn = assign_optimal(rows, n_cand, uc)
        # compare COSTS (ties can differ in assignment but not in total)
        assert abs(_total(asn, rows, uc) - _brute(rows, n_cand, uc)) < 1e-9


def test_stays_unmatched_when_cheaper():
    assert assign_optimal([[5.0]], 1, unmatched_cost=1.0) == [None]


def test_injective_assignment_under_contention():
    asn = assign_optimal([[0.1, 2.0], [0.2, 3.0]], 2, unmatched_cost=10.0)
    assert sorted(asn) == [0, 1]


def test_scales_to_40x8_instantly():
    # the old brute-force enumeration was O(41^8) ~ 8e12 here; Hungarian is O(n^3)
    rows = [[float(abs(i - j)) for j in range(40)] for i in range(8)]
    t0 = time.time()
    asn = assign_optimal(rows, 40, 1.0)
    assert time.time() - t0 < 0.5
    assert asn == list(range(8))


# ------------------------------------------------------------------ _apply_f_override
def test_degenerate_pair_rescaled_and_shifted():
    # degenerate Pi pair (two roots) + a lone Sigma; the override must rescale the PAIR so
    # the group total equals f_lit, and shift both components to the experimental W
    chans = [(8.30, 0.09, 15.0), (8.3000001, 0.09, 15.0), (9.50, 0.010, 16.0)]
    out = _apply_f_override(chans, {8.024: 0.176}, verbose=False)
    pair = [c for c in out if abs(c[0] - 8.024) < 1e-6]
    assert len(pair) == 2
    assert abs(sum(c[1] for c in pair) - 0.176) < 1e-9
    assert out[2] == chans[2]  # unmatched channel untouched


def test_out_of_range_override_skipped():
    chans = [(8.30, 0.09, 15.0), (8.3000001, 0.09, 15.0), (9.50, 0.010, 16.0)]
    assert _apply_f_override(chans, {12.0: 0.3}, verbose=False, dW_max=1.2) == chans


def test_two_overrides_assigned_optimally_not_greedily():
    chans = [(10.70, 0.006, 16.9), (11.30, 0.100, 16.9)]
    out = _apply_f_override(chans, {10.777: 0.008, 11.396: 0.124}, verbose=False)
    assert abs(out[0][1] - 0.008) < 1e-9
    assert abs(out[1][1] - 0.124) < 1e-9


def test_state_metadata_disambiguates_close_pi_and_sigma_overrides():
    channels = [(7.00, 0.0202, 12.0), (7.11, 0.0289, 12.0)]
    overrides = [
        (6.50, 0.013416, "C2Pi"),
        (6.61, 0.014711, "D2Sigma+"),
    ]
    dipoles = [
        np.array([1.0, 0.0, 0.0]),  # perpendicular: Pi
        np.array([0.0, 0.0, 1.0]),  # parallel: Sigma
    ]

    out = _apply_f_override(
        channels, overrides, verbose=False, shift_W=False, dipoles=dipoles
    )

    assert np.isclose(out[0][1], 0.013416)
    assert np.isclose(out[1][1], 0.014711)


# ------------------------------------------------------------------ state_matched
# Adversarial CO A1Pi case: a WRONG lone root sits closer in energy (8.03 vs expt 8.024)
# than the RIGHT degenerate Pi pair (8.10); f is identical. Energy+intensity alone picks
# the imposter; the degeneracy-pattern + polarization terms must flip the assignment.
_TRANSITIONS = [
    (8.10, 0.088, 15.0),
    (8.1000001, 0.088, 15.0),  # true A1Pi pair (perp dipoles)
    (8.03, 0.176, 15.5),  # imposter lone root (parallel)
    (10.70, 0.008, 16.9),  # B1Sigma+ (parallel)
]
_DIPOLES = [
    np.array([1.2, 0.0, 0.0]),
    np.array([0.0, 1.2, 0.0]),
    np.array([0.0, 0.0, 1.7]),
    np.array([0.0, 0.0, 0.4]),
]


def test_legacy_cost_picks_imposter():
    # documents the OLD failure mode: with the symmetry terms off, energy proximity wins
    res = xdata.state_matched("CO", _TRANSITIONS, 14.01, w_sym=0.0, w_pol=0.0)
    a = next(r for r in res if r["state"] == "A1Pi")
    assert a["W_model"] is not None and abs(a["W_model"] - 8.03) < 1e-6


def test_degeneracy_term_alone_picks_pi_pair():
    res = xdata.state_matched("CO", _TRANSITIONS, 14.01)
    a = next(r for r in res if r["state"] == "A1Pi")
    assert a["W_model"] is not None and abs(a["W_model"] - 8.10) < 1e-3


def test_polarization_term_confirms_pi_pair_and_sigma_root():
    res = xdata.state_matched("CO", _TRANSITIONS, 14.01, dipoles=_DIPOLES)
    a = next(r for r in res if r["state"] == "A1Pi")
    assert a["W_model"] is not None and abs(a["W_model"] - 8.10) < 1e-3
    b = next(r for r in res if r["state"] == "B1Sigma+")
    assert b["W_model"] is not None and abs(b["W_model"] - 10.70) < 1e-6
    e = next(r for r in res if r["state"] == "E1Pi")
    assert e["W_model"] is None or abs(e["W_model"] - 8.03) > 0


def test_nonlinear_labels_unaffected_by_symmetry_terms():
    res = xdata.state_matched(
        "H2O", [(7.6, 0.05, 12.6)], 12.62, dipoles=[np.array([0.3, 0.1, 0.2])]
    )
    assert len(res) == 1 and res[0]["W_model"] is not None


# ------------------------------------------------------------------ triplet_matched
def test_triplet_matching_degeneracy_aware():
    T = np.logspace(np.log10(5), 3, 60)

    def bump(W, h):
        return h * np.exp(-0.5 * ((np.log(T / (2.0 * W))) / 0.6) ** 2) * (T > W)

    # a3Pi (expects a 2-root group) sits at 6.006; a lone root at 6.20 is CLOSER than the
    # true pair at 6.30 -- the degeneracy term must steer the match to the pair.
    trip = [
        dict(W_eV=6.30, B_eV=15.0, sigma=bump(6.30, 0.5)),
        dict(W_eV=6.3000001, B_eV=15.0, sigma=bump(6.30, 0.5)),
        dict(W_eV=6.20, B_eV=16.0, sigma=bump(6.20, 0.4)),
        dict(W_eV=6.90, B_eV=15.5, sigma=bump(6.90, 0.1)),
    ]
    res = xdata.triplet_matched("CO", trip, T)
    a = next(r for r in res if r["state"].startswith("a3Pi"))
    assert a["W_model"] is not None and abs(a["W_model"] - 6.30) < 1e-3
    ap = next(r for r in res if r["state"].startswith("a'3Sigma+"))
    assert ap["W_model"] is not None and abs(ap["W_model"] - 6.90) < 1e-6
    b = next(r for r in res if r["state"].startswith("b3Sigma+"))
    assert b["W_model"] is None


def test_actual_channel_curves_drive_peak_fallback(monkeypatch):
    """GOS/exchange curves can have a different peak ordering from their BEf proxies.
    When those curves are available, assignment and reporting must use the same model.
    """
    from excitation import _bef

    T = np.linspace(6.01, 100.0, 200)
    reference = _bef(T, 6.1, 0.05, 10.0)
    monkeypatch.setitem(
        xdata.EXPERIMENT,
        "synthetic",
        {
            "channels": [
                {
                    "name": "A1Sigma+",
                    "W_eV": 6.0,
                    "allowed": True,
                    "E": T,
                    "sigma": reference,
                }
            ]
        },
    )
    transitions = [(5.9, 1e-4, 10.0), (6.1, 0.05, 10.0)]
    curves = [reference, 0.05 * reference]

    (matched,) = xdata.state_matched(
        "synthetic",
        transitions,
        10.0,
        curves=curves,
        T_eV=T,
        w_sym=0.0,
        w_pol=0.0,
    )

    assert matched["W_model"] == 5.9
    assert np.isclose(matched["peak_model"], reference.max())
