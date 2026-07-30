"""Tests for the unified xsec pipeline: species resolution, config plumbing, result
assembly (fast, no pyscf), and a slow end-to-end H2 run (--runslow).
"""

import numpy as np
import pytest

import xsec
from calculate import IonizationResult
from excitation import ExcitationResult
from xsec.species import FORBIDDEN_OFF, GEOM, MOLECULES, REGISTRY, SPECIES


# ------------------------------------------------------------------ species resolution
def test_resolve_by_label_and_case_insensitive():
    assert xsec.resolve("CO2").label == "CO2"
    assert xsec.resolve("co2").label == "CO2"


def test_resolve_by_registry_smiles():
    assert xsec.resolve("O=C=O").label == "CO2"
    assert xsec.resolve("[C-]#[O+]").label == "CO"


def test_resolve_unknown_smiles_gives_generic_ab_initio_record():
    sp = xsec.resolve("C1=CC=CC=C1")  # benzene: not in the registry
    assert sp.smiles == "C1=CC=CC=C1"
    assert sp.ip_ev is None and sp.geometry is None  # default ab initio path
    kw = sp.excitation_kwargs()
    assert kw["f_override"] is None  # no literature data to lean on


def test_unknown_process_raises():
    with pytest.raises(ValueError, match="unknown process"):
        xsec.cross_sections("H2O", processes=("excitation", "elastic"))


def test_prepare_request_normalizes_and_exposes_pipeline_inputs():
    request = xsec.prepare_request(
        "co2",
        [5.0, 10.0, 20.0],
        processes="excitation",
        level="gos_bed",
        excitation_kwargs={"nstates": 6},
    )
    assert request.species.label == "CO2"
    assert request.processes == ("excitation",)
    assert request.ionization_level == "gos-bed"
    assert request.excitation_overrides == {"nstates": 6}
    assert np.array_equal(request.T_eV, [5.0, 10.0, 20.0])


@pytest.mark.parametrize(
    "grid,match",
    [
        ([5.0], "at least two"),
        ([5.0, 5.0], "strictly increasing"),
        ([5.0, np.nan], "finite"),
        ([0.0, 5.0], "positive"),
    ],
)
def test_prepare_request_rejects_invalid_energy_grids(grid, match):
    with pytest.raises(ValueError, match=match):
        xsec.prepare_request("H2O", grid)


def test_pipeline_runs_only_selected_stage(monkeypatch):
    pipeline = xsec.CrossSectionPipeline.from_input(
        "H2O", [5.0, 10.0], processes="excitation"
    )
    excitation = object()
    monkeypatch.setattr(pipeline, "run_excitation", lambda: excitation)

    result = pipeline.run()

    assert result.species.label == "H2O"
    assert result.excitation is excitation
    assert result.ionization is None


def test_cli_parses_pipeline_inputs():
    from xsec.__main__ import parse_args

    args = parse_args(
        [
            "CO2",
            "--process",
            "excitation",
            "--tmin",
            "6",
            "--tmax",
            "60",
            "--npts",
            "12",
            "--rate",
            "2,5",
        ]
    )

    assert args.process == "excitation"
    assert (args.tmin, args.tmax, args.npts) == (6.0, 60.0, 12)
    assert np.array_equal(args.rate, [2.0, 5.0])


@pytest.mark.parametrize(
    "arguments",
    [
        ["CO2", "--tmin", "0"],
        ["CO2", "--tmin", "20", "--tmax", "10"],
        ["CO2", "--npts", "1"],
        ["CO2", "--rate=-1,5"],
    ],
)
def test_cli_rejects_invalid_pipeline_inputs(arguments):
    from xsec.__main__ import parse_args

    with pytest.raises(SystemExit):
        parse_args(arguments)


# ------------------------------------------------------------------ registry integrity
def test_registry_records_are_complete():
    for s in REGISTRY:
        assert (
            s.geometry
        ), f"{s.label}: registry species must carry an explicit geometry"
        assert s.ip_ev and s.ip_ev > 0, f"{s.label}: missing experimental IP"
        assert s.smiles


def test_registry_legacy_views_consistent():
    """The legacy table shapes re-exported for scripts.generate.excitation / scripts.validation.excitation
    must stay in lockstep with the Species records."""
    assert [m[0] for m in MOLECULES] == [s.label for s in REGISTRY]
    for label, smi, ip, basis, ecp, spin in MOLECULES:
        s = SPECIES[label]
        assert (smi, ip, basis, ecp, spin) == (
            s.smiles,
            s.ip_ev,
            s.basis,
            s.ecp,
            s.spin,
        )
        assert GEOM[label] == s.geometry


def test_per_species_settings_reach_solver_kwargs():
    co = SPECIES["CO"].excitation_kwargs(use_literature_f=False)
    assert co["triplet_boost"] == (3.0, 1.2)  # calibrated CO a3Pi enhancement
    assert co["include_forbidden"] is True
    for label in FORBIDDEN_OFF:  # open-shell radicals: forbidden off
        assert (
            SPECIES[label].excitation_kwargs(use_literature_f=False)[
                "include_forbidden"
            ]
            is False
        )
    no2 = SPECIES["NO2"].ionization_kwargs()
    assert no2["reference"] == "rohf" and no2["ip_eV"] == 9.59
    assert SPECIES["CH4"].ionization_kwargs()["ip_eV"] == 13.60  # vertical-IP override
    xe = SPECIES["Xe"].ionization_kwargs()
    assert xe["basis"] == "def2-tzvpd"
    assert xe["ecp"] == "def2-tzvp"


def test_literature_f_override_wired_for_evaluated_species():
    ov = SPECIES["CO"].excitation_kwargs()["f_override"]
    assert ov, "CO has literature oscillator strengths; they must reach solve()"
    assert all(len(entry) == 3 and entry[1] > 0 and entry[2] for entry in ov)


# ------------------------------------------------------------------ result assembly (synthetic)
def _synthetic_result():
    T = np.logspace(np.log10(5.0), 3.0, 120)
    dip = 0.8 * np.exp(-0.5 * (np.log(T / 40.0)) ** 2) * (T > 8.0)
    trip = 0.3 * np.exp(-0.5 * (np.log(T / 12.0) / 0.5) ** 2) * (T > 6.0)
    exc = ExcitationResult(
        smiles="O",
        IP_eV=12.62,
        transitions=[(8.0, 0.05, 13.0)],
        T_eV=T,
        sigma=dip,
        channel_curves=[dip],
        triplets=[dict(W_eV=6.0, B_eV=13.0, sigma=trip)],
        sigma_triplet=trip,
    )
    ion = IonizationResult(
        T_eV=T,
        sigma=2.0 * np.exp(-0.5 * (np.log(T / 90.0)) ** 2) * (T > 12.6),
        level="beb",
    )
    return xsec.CrossSections(
        molecule="H2O",
        species=xsec.resolve("H2O"),
        T_eV=T,
        excitation=exc,
        ionization=ion,
    )


def test_cross_sections_totals_and_rates():
    res = _synthetic_result()
    assert np.allclose(
        res.sigma_excitation, res.excitation.sigma + res.excitation.sigma_triplet
    )
    rates = res.rates(Te_eV=[2.0, 5.0, 10.0])
    assert set(rates) == {"excitation", "ionization"}
    for k in rates.values():
        assert k.shape == (3,) and np.all(k > 0)
        assert np.all(np.diff(k) > 0)  # both processes have thresholds: k rises with Te


def test_cross_sections_outputs(tmp_path):
    res = _synthetic_result()
    csv = res.save_csv(out=str(tmp_path))
    png = res.plot(out=str(tmp_path))
    assert csv.endswith("cross_sections.csv")
    assert png.endswith("cross_sections.png")
    data = np.genfromtxt(csv, delimiter=",", names=True)
    names = data.dtype.names
    assert "sigma_excitation_A2" in names and "sigma_ionization_A2" in names
    assert np.allclose(data["sigma_excitation_A2"], res.sigma_excitation, rtol=1e-5)
    import os

    assert os.path.getsize(png) > 0
    assert "H2O" in res.summary() and "excitation" in res.summary()


def test_single_process_outputs_do_not_overwrite(tmp_path):
    from dataclasses import replace
    import os

    combined = _synthetic_result()
    excitation = replace(combined, ionization=None)
    ionization = replace(combined, excitation=None)

    excitation_csv = excitation.save_csv(out=str(tmp_path))
    ionization_csv = ionization.save_csv(out=str(tmp_path))
    excitation_png = excitation.plot(out=str(tmp_path))
    ionization_png = ionization.plot(out=str(tmp_path))

    assert excitation_csv.endswith("excitation_cross_sections.csv")
    assert ionization_csv.endswith("ionization_cross_sections.csv")
    assert excitation_png.endswith("excitation_cross_sections.png")
    assert ionization_png.endswith("ionization_cross_sections.png")
    paths = (excitation_csv, ionization_csv, excitation_png, ionization_png)
    assert len(set(paths)) == 4
    assert all(os.path.getsize(path) > 0 for path in paths)


# ------------------------------------------------------------------ end-to-end (slow)
@pytest.mark.slow
def test_pipeline_end_to_end_h2(tmp_path):
    """Full molecule-in -> both-cross-sections-out on H2 with cheap settings. Physics
    sanity: thresholds respected, interior peaks, and the H2 BEB ionization peak within
    the known ~1.0 A^2 ballpark (measured 0.97 A^2 near 70 eV, Straub et al. 1996)."""
    pytest.importorskip("pyscf")
    pytest.importorskip("rdkit")
    T = np.logspace(np.log10(8.0), 3.0, 100)
    res = xsec.cross_sections(
        "[H][H]",
        T,
        level="beb",
        excitation_kwargs=dict(
            basis="aug-cc-pvdz",
            nstates=6,
            include_triplets=False,
            include_forbidden=False,
            born="dipole",
            geom="mmff",
            fc_width=0.0,
        ),
        ionization_kwargs=dict(basis="cc-pvdz"),
    )
    # excitation: positive with an interior peak, zero below the first threshold
    sx = res.sigma_excitation
    assert sx.max() > 0.0
    ipk = int(np.argmax(sx))
    assert 0 < ipk < len(T) - 1
    Wmin = min(w for w, _f, _b in res.excitation.transitions)
    assert np.all(sx[T < Wmin] == 0.0)
    # ionization: zero below threshold, peak in the known ballpark
    si = res.sigma_ionization
    assert np.all(si[T < 10.0] == 0.0)  # B(H2) ~ 16 eV Koopmans
    jpk = int(np.argmax(si))
    assert 0 < jpk < len(T) - 1
    assert 0.7 <= si[jpk] <= 1.3, f"H2 BEB peak {si[jpk]:.2f} A^2 outside [0.7, 1.3]"
    assert 40.0 <= T[jpk] <= 120.0
    # outputs
    csv = res.save_csv(out=str(tmp_path))
    assert np.genfromtxt(csv, delimiter=",", names=True).shape[0] == len(T)
