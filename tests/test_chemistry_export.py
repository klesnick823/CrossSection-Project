"""Tests for the plasma-chemistry TOML exporter (xsec/chemistry.py). Fast, no pyscf: uses
synthetic cross-section results and validates the emitted TOML with tomllib plus the rate
CSVs against the shared Maxwellian integrator."""

import os
import tomllib

import numpy as np
import pytest

import xsec
from calculate import IonizationResult
from excitation import ExcitationResult
from rate_coeffs import maxwell_rate
from xsec.chemistry import default_gamma, export_chemistry, molecular_mass_amu


def _bump(T, W, h, w=0.6):
    return h * np.exp(-0.5 * (np.log(T / (3.0 * W)) / w) ** 2) * (T > W)


def _synthetic(label="H2O"):
    T = np.logspace(np.log10(5.0), 3.0, 150)
    c1, c2 = _bump(T, 7.5, 0.30), _bump(T, 9.9, 0.10)
    trip = _bump(T, 6.0, 0.20)
    exc = ExcitationResult(
        smiles="O",
        IP_eV=12.62,
        transitions=[(7.5, 0.05, 13.0), (9.9, 0.02, 14.0)],
        T_eV=T,
        sigma=c1 + c2,
        channel_curves=[c1, c2],
        triplets=[dict(W_eV=6.0, B_eV=13.0, sigma=trip)],
        sigma_triplet=trip,
    )
    ion = IonizationResult(T_eV=T, sigma=_bump(T, 12.6, 2.0), level="beb")
    return xsec.CrossSections(
        molecule=label,
        species=xsec.resolve(label),
        T_eV=T,
        excitation=exc,
        ionization=ion,
    )


def _load(path):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def test_toml_structure_and_species_block(tmp_path):
    res = _synthetic()
    path = export_chemistry(
        res,
        outdir=str(tmp_path),
        te="1:20:20",
        flow_rate_kg_s=5e-6,
        temperature_K=500.0,
        verbose=False,
    )
    cfg = _load(path)
    (sp,) = cfg["species"]
    assert sp["symbol"] == "H2O"
    assert sp["name"] == "Water"  # registry fullname
    assert sp["max_charge"] == 1
    assert abs(sp["gamma"] - 1.30) < 1e-6  # polyatomic heuristic
    assert abs(sp["mass"] - 18.015) < 0.01  # rdkit MolWt
    assert sp["flow_rate_kg_s"] == 5e-6
    assert sp["temperature_K"] == 500.0


def test_lumped_excitation_and_ionization_reactions(tmp_path):
    res = _synthetic()
    path = export_chemistry(res, outdir=str(tmp_path), te="1:20:20", verbose=False)
    cfg = _load(path)
    kinds = [r["type"] for r in cfg["reactions"]]
    assert kinds == ["excitation", "electron_impact"]
    exc, ion = cfg["reactions"]
    # lumped energy_eV = rate-weighted mean threshold: strictly inside the channel range
    assert 6.0 < exc["energy_eV"] < 9.9
    assert exc["target_species"] == "H2O"
    assert ion["equation"] == "H2O + e -> H2O(+) + 2e"
    for r in cfg["reactions"]:
        assert os.path.exists(os.path.join(str(tmp_path), r["rate_coeff_file"]))


def test_rate_files_match_shared_integrator(tmp_path):
    res = _synthetic()
    export_chemistry(res, outdir=str(tmp_path), te="1:20:20", fmt="csv", verbose=False)
    d = np.loadtxt(
        os.path.join(str(tmp_path), "ionization_H2O.csv"), delimiter=",", skiprows=1
    )
    Te, k = d[:, 0], d[:, 1]
    assert np.allclose(k, maxwell_rate(res.T_eV, res.sigma_ionization, Te), rtol=1e-6)
    assert np.all(np.diff(k) > 0)  # thresholded process: k rises with Te
    with open(os.path.join(str(tmp_path), "ionization_H2O.csv")) as fh:
        assert fh.readline().strip() == "Te_eV,k_m3s"


def test_per_channel_mode_uses_true_thresholds(tmp_path):
    res = _synthetic()
    path = export_chemistry(
        res,
        outdir=str(tmp_path),
        te="1:20:20",
        fmt="csv",
        per_channel=True,
        verbose=False,
    )
    cfg = _load(path)
    exc = [r for r in cfg["reactions"] if r["type"] == "excitation"]
    assert sorted(round(r["energy_eV"], 2) for r in exc) == [6.0, 7.5, 9.9]
    for r in exc:
        f = os.path.join(str(tmp_path), r["rate_coeff_file"])
        assert os.path.exists(f)
        k = np.loadtxt(f, delimiter=",", skiprows=1)[:, 1]
        assert np.all(k >= 0) and k.max() > 0


def test_min_peak_frac_drops_weak_channels(tmp_path):
    res = _synthetic()
    path = export_chemistry(
        res,
        outdir=str(tmp_path),
        te="1:20:20",
        per_channel=True,
        min_peak_frac=0.5,
        verbose=False,
    )
    cfg = _load(path)
    exc = [r for r in cfg["reactions"] if r["type"] == "excitation"]
    # peaks are 0.30 (7.5 eV), 0.20 (6.0 eV triplet), 0.10 (9.9 eV); the 0.5 cut
    # (>= 0.15) drops only the weakest channel
    assert sorted(round(r["energy_eV"], 2) for r in exc) == [6.0, 7.5]


def test_supplied_curves_bypass_pipeline(tmp_path):
    """The CSV-driven path: channels + ionization on their own grids, no pipeline run
    (would need pyscf and hours) and no CrossSections object."""
    E = np.logspace(np.log10(5.0), 3.0, 120)
    chans = [(7.5, _bump(E, 7.5, 0.3))]
    E_ion = np.logspace(np.log10(13.0), 3.0, 90)
    path = export_chemistry(
        "CO2",
        outdir=str(tmp_path),
        te="1:20:20",
        excitation_channels=(E, chans),
        ionization_curve=(E_ion, _bump(E_ion, 13.8, 1.5)),
        verbose=False,
    )
    cfg = _load(path)
    assert cfg["species"][0]["symbol"] == "CO2"
    assert abs(cfg["species"][0]["mass"] - 44.009) < 0.01
    assert [r["type"] for r in cfg["reactions"]] == ["excitation", "electron_impact"]


def test_truncated_grid_warns_in_toml(tmp_path):
    """Te grid needing sigma beyond the stored energy range must leave a visible warning."""
    E = np.logspace(np.log10(5.0), 2.0, 60)  # sigma only to 100 eV
    path = export_chemistry(
        "CO2",
        outdir=str(tmp_path),
        te="1:50:10",
        excitation_channels=(E, [(7.5, _bump(E, 7.5, 0.3))]),
        verbose=False,
    )
    text = open(path).read()
    assert "WARNING" in text and "truncated" in text
    _load(path)  # still valid TOML


def test_gamma_and_mass_helpers():
    pytest.importorskip("rdkit")
    assert abs(default_gamma("[Xe]") - 5.0 / 3.0) < 1e-9
    assert abs(default_gamma("[C-]#[O+]") - 1.4) < 1e-9
    assert abs(default_gamma("O") - 1.30) < 1e-9  # H2O: 3 atoms
    assert abs(molecular_mass_amu("[C-]#[O+]") - 28.01) < 0.01


# ------------------------------------------------------------------ auto pipeline
def _write_model_csvs(root, label="H2O", W=7.5, ion_W=12.6):
    """Lay out the directory structure the auto-discovery expects, with synthetic data.
    ion_W must sit near the species' registry IP or the threshold guard (correctly)
    rejects the ionization file."""
    T = np.logspace(np.log10(5.0), 3.0, 100)
    exc_dir = os.path.join(root, "validation_data", "excitation data")
    os.makedirs(exc_dir, exist_ok=True)
    sig = _bump(T, W, 0.3)
    np.savetxt(
        os.path.join(exc_dir, f"{label}_excitation.csv"),
        np.column_stack([T, sig, sig]),
        delimiter=",",
        header=f"T_eV,sigma_dipole_A2,ch1_{W:.2f}eV_f0.050",
        comments="",
    )
    ion_dir = os.path.join(root, "results", label)
    os.makedirs(ion_dir, exist_ok=True)
    np.savetxt(
        os.path.join(ion_dir, "ionization_cross_sections.csv"),
        np.column_stack([T, _bump(T, ion_W, 2.0)]),
        delimiter=",",
        header="T_eV,sigma_ionization_A2",
        comments="",
    )


def test_generate_auto_discovers_existing_csvs(tmp_path):
    from xsec.chemistry import generate_chemistry_files

    _write_model_csvs(str(tmp_path))
    out = str(tmp_path / "chem")
    written = generate_chemistry_files(
        ["H2O"], outdir=out, te="1:20:20", base_dir=str(tmp_path), verbose=False
    )
    assert os.path.relpath(written[0], out) == os.path.join(
        "H2O", "H2O_chemistry.toml"
    )
    cfg = _load(written[0])
    assert [r["type"] for r in cfg["reactions"]] == ["excitation", "electron_impact"]
    assert abs(cfg["reactions"][0]["energy_eV"] - 7.5) < 0.01  # single channel: true W


def test_generate_preserves_arbitrary_smiles(tmp_path):
    import unittest.mock as mock

    from xsec.chemistry import generate_chemistry_files
    from xsec.species import DEFAULT_T_EV

    excitation = _synthetic().excitation
    ionization = IonizationResult(
        T_eV=DEFAULT_T_EV,
        sigma=_bump(DEFAULT_T_EV, 13.6, 1.0),
        level="beb",
    )
    with (
        mock.patch(
            "xsec.pipeline.excitation_cross_section", return_value=excitation
        ) as run_excitation,
        mock.patch(
            "xsec.pipeline.ionization_cross_section", return_value=ionization
        ) as run_ionization,
    ):
        written = generate_chemistry_files(
            ["[H]"],
            outdir=str(tmp_path / "chem"),
            base_dir=str(tmp_path),
            compute_missing_excitation=True,
            verbose=False,
            overrides={"H": {"name": "hydrogen"}},
        )

    assert run_excitation.call_args.args[0] == "[H]"
    assert run_ionization.call_args.args[0] == "[H]"
    assert os.path.relpath(written[0], str(tmp_path / "chem")) == os.path.join(
        "hydrogen", "H_chemistry.toml"
    )
    cfg = _load(written[0])
    assert cfg["species"][0]["symbol"] == "H"
    assert cfg["species"][0]["name"] == "hydrogen"
    assert cfg["species"][0]["mass"] == pytest.approx(1.008, abs=0.001)
    assert [r["type"] for r in cfg["reactions"]] == [
        "excitation",
        "electron_impact",
    ]


def test_generate_combined_multispecies_file(tmp_path):
    from xsec.chemistry import generate_chemistry_files

    _write_model_csvs(str(tmp_path), "H2O", W=7.5)
    _write_model_csvs(str(tmp_path), "CO2", W=8.8)
    out = str(tmp_path / "chem")
    written = generate_chemistry_files(
        ["H2O", "CO2"],
        outdir=out,
        te="1:20:20",
        base_dir=str(tmp_path),
        verbose=False,
        flow_rate_kg_s=5e-6,
        overrides={"CO2": {"max_charge": 2}},
    )
    combined = written[-1]
    assert combined.endswith("chemistry.toml")
    assert {
        os.path.relpath(os.path.dirname(path), out) for path in written[:-1]
    } == {"H2O", "CO2"}
    cfg = _load(combined)
    assert [s["symbol"] for s in cfg["species"]] == ["H2O", "CO2"]
    assert all(s["flow_rate_kg_s"] == 5e-6 for s in cfg["species"])
    assert cfg["species"][0]["max_charge"] == 1
    assert cfg["species"][1]["max_charge"] == 2  # per-species override applied
    assert len([r for r in cfg["reactions"] if r["type"] == "electron_impact"]) == 2
    # every referenced rate file exists next to the combined config
    for r in cfg["reactions"]:
        assert os.path.exists(os.path.join(out, r["rate_coeff_file"]))
    assert all(
        r["rate_coeff_file"].startswith(("H2O/", "CO2/")) for r in cfg["reactions"]
    )


# ------------------------------------------------------------------ elastic + config
_LXCAT_FIXTURE = """\
ELASTIC
CO2
 1.240000e-5
SPECIES: e / CO2
PROCESS: E + CO2 -> E + CO2, Elastic
COLUMNS: Energy (eV) | Cross section (m2)
-----------------------------
 0.000000e+0\t6.000000e-19
 1.000000e+0\t5.000000e-19
 1.000000e+1\t1.000000e-19
 1.000000e+3\t1.000000e-20
-----------------------------

EXCITATION
CO2 -> CO2(v1)
 8.300000e-2
-----------------------------
 8.300000e-2\t0.000000e+0
 1.000000e+0\t1.000000e-20
-----------------------------
"""


def test_elastic_from_lxcat_parses_and_converts(tmp_path):
    from xsec.chemistry import elastic_from_lxcat

    p = tmp_path / "set.txt"
    p.write_text(_LXCAT_FIXTURE)
    E, sig = elastic_from_lxcat(str(p), "CO2")
    assert E[0] == 0.0 and E[-1] == 1000.0
    assert abs(sig[0] - 60.0) < 1e-9  # 6e-19 m^2 = 60 A^2
    with pytest.raises(ValueError):
        elastic_from_lxcat(str(p), "N2")  # species not in the file


def test_export_emits_real_elastic_entry(tmp_path):
    res = _synthetic()
    E_el = np.logspace(-2, 3, 50)
    sig_el = 60.0 / (1.0 + E_el)
    path = export_chemistry(
        res,
        outdir=str(tmp_path),
        te="1:20:20",
        fmt="csv",
        elastic_curve=(E_el, sig_el),
        verbose=False,
    )
    cfg = _load(path)
    kinds = [r["type"] for r in cfg["reactions"]]
    assert kinds == ["elastic", "excitation", "electron_impact"]
    ela = cfg["reactions"][0]
    assert ela["target_species"] == "H2O"
    d = np.loadtxt(
        os.path.join(str(tmp_path), ela["rate_coeff_file"]), delimiter=",", skiprows=1
    )
    assert np.allclose(d[:, 1], maxwell_rate(E_el, sig_el, d[:, 0]), rtol=1e-6)
    assert "# [[reactions]]" not in open(path).read()  # stub replaced by the real entry


def test_generate_with_config_applies_values_and_lxcat(tmp_path):
    from xsec.chemistry import generate_chemistry_files

    _write_model_csvs(str(tmp_path), "CO2", W=8.8, ion_W=13.9)
    lx = tmp_path / "CO2_set.txt"
    lx.write_text(_LXCAT_FIXTURE)
    config = {
        "defaults": {"flow_rate_kg_s": 2e-6, "temperature_K": 700.0},
        "species": {"CO2": {"max_charge": 2, "lxcat": "CO2_set.txt"}},
    }
    written = generate_chemistry_files(
        ["CO2"],
        outdir=str(tmp_path / "chem"),
        te="1:20:20",
        base_dir=str(tmp_path),
        config=config,
        verbose=False,
    )
    cfg = _load(written[0])
    sp = cfg["species"][0]
    assert sp["flow_rate_kg_s"] == 2e-6 and sp["temperature_K"] == 700.0
    assert sp["max_charge"] == 2
    assert [r["type"] for r in cfg["reactions"]] == [
        "elastic",
        "excitation",
        "electron_impact",
    ]


def test_label_keyed_cache_trusted_despite_koopmans_offset(tmp_path):
    """A label-keyed cache is trusted even when its Koopmans onset differs from the experimental IP."""
    import unittest.mock as mock
    from xsec.chemistry import generate_chemistry_files

    _write_model_csvs(str(tmp_path), "NO", W=5.5, ion_W=14.5)  # far from IP on purpose
    with mock.patch(
        "xsec.pipeline.ionization_cross_section",
        side_effect=RuntimeError("recompute reached"),
    ):
        written = generate_chemistry_files(
            ["NO"],
            outdir=str(tmp_path / "chem"),
            te="1:20:20",
            base_dir=str(tmp_path),
            verbose=False,
        )
    cfg = _load(written[0])
    assert any(r["type"] == "electron_impact" for r in cfg["reactions"])


# ------------------------------------------------------------------ HallThruster format
def test_hallthruster_format_nonelastic_files(tmp_path):
    """Default format matches HallThruster.jl's loader (reactions.jl): line 1 is
    '<label> (eV): <value>' (energy parsed from AFTER the colon), line 2 a column
    header, then whitespace rows of (mean electron energy 0..255, rate). k(0)=0 and
    k(eps) = <sigma v> at Te = eps/1.5."""
    res = _synthetic()
    path = export_chemistry(res, outdir=str(tmp_path), verbose=False)  # default fmt
    cfg = _load(path)
    for r in cfg["reactions"]:
        assert r["rate_coeff_file"].endswith(".dat")
    with open(os.path.join(str(tmp_path), "excitation_H2O.dat")) as fh:
        line1 = fh.readline()
        assert line1.startswith("Excitation energy (eV):")
        Wbar = float(line1.split(":")[1])
        assert 6.0 < Wbar < 9.9
        assert fh.readline().startswith("Energy (eV)")
    d = np.loadtxt(os.path.join(str(tmp_path), "excitation_H2O.dat"), skiprows=2)
    assert d.shape == (256, 2)
    assert d[0, 0] == 0.0 and d[0, 1] == 0.0
    assert d[-1, 0] == 255.0
    sig_tot = res.excitation.sigma + res.excitation.sigma_triplet
    eps = 30.0
    assert np.isclose(
        d[int(eps), 1], maxwell_rate(res.T_eV, sig_tot, eps / 1.5)[0], rtol=1e-6
    )
    with open(os.path.join(str(tmp_path), "ionization_H2O.dat")) as fh:
        line1 = fh.readline()
        assert line1.startswith("Ionization energy (eV):")
        assert abs(float(line1.split(":")[1]) - 12.62) < 1e-6  # H2O registry IP


def test_hallthruster_format_elastic_has_no_energy_line(tmp_path):
    res = _synthetic()
    E_el = np.logspace(-2, 3, 50)
    export_chemistry(
        res,
        outdir=str(tmp_path),
        verbose=False,
        elastic_curve=(E_el, 60.0 / (1.0 + E_el)),
    )
    with open(os.path.join(str(tmp_path), "elastic_H2O.dat")) as fh:
        assert fh.readline().startswith("Energy (eV)")  # column header first
    d = np.loadtxt(os.path.join(str(tmp_path), "elastic_H2O.dat"), skiprows=1)
    assert d.shape == (256, 2) and d[0, 1] == 0.0


def test_elastic_file_and_extra_reactions_passthrough(tmp_path):
    """elastic_file references an existing rate table (nothing written); extra_reactions
    are appended verbatim -- the pattern used to pull HallThruster.jl's bundled Xe
    elastic and multi-charge ionization steps into a generated propellant config."""
    res = _synthetic()
    extra = [
        dict(
            type="electron_impact",
            equation="H2O + e -> H2O(2+) + 3e",
            rate_coeff_file="ionization_H2O_H2O2+.dat",
        )
    ]
    path = export_chemistry(
        res,
        outdir=str(tmp_path),
        verbose=False,
        elastic_file="elastic_H2O.dat",
        extra_reactions=extra,
    )
    cfg = _load(path)
    kinds = [r["type"] for r in cfg["reactions"]]
    assert kinds == ["elastic", "excitation", "electron_impact", "electron_impact"]
    assert cfg["reactions"][0]["rate_coeff_file"] == "elastic_H2O.dat"
    assert not os.path.exists(os.path.join(str(tmp_path), "elastic_H2O.dat"))
    assert cfg["reactions"][-1]["equation"] == "H2O + e -> H2O(2+) + 3e"
