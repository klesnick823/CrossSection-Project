# Electron-impact cross sections from first principles

Ab initio **electron-impact excitation and ionization cross sections** for an arbitrary
molecule, given as a parameter (a registry label or any SMILES string). Built on pyscf +
rdkit; predictive rather than fitted — the excitation model is the BEf/Ochkur–Rudge family
(Kim, PRA 64, 032713), the ionization model is the Kim–Rudd binary-encounter family
(BEB/BED, PRA 50, 3954) with an ab initio GOS dipole.

## Quickstart

Create the environment once after cloning:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# the unified pipeline: both processes for one molecule
python -m xsec CO2                       # registry label (curated experimental inputs)
python -m xsec "O=C=O"                   # same molecule, resolved by SMILES
python -m xsec "C1=CC=CC=C1" --name benzene   # any SMILES: fully ab initio mode
python -m xsec H2O --rate 2,5,10         # + Maxwellian rate coefficients k(Te)
python -m xsec "[Xe]" --process ionization --level bed
```

Outputs land in `results/<label>/`. A combined run writes
`cross_sections.csv` and `.png`; separate runs write
`excitation_cross_sections.*` or `ionization_cross_sections.*` so they do not
overwrite each other.

Documentation is split into two files: [MODEL_USAGE.tex](MODEL_USAGE.tex) for running the code and [MODEL_PHYSICS.tex](MODEL_PHYSICS.tex) for the equations and assumptions.

From Python:

```python
import numpy as np
from xsec import cross_sections

res = cross_sections("CO2")                  # or any SMILES
res.sigma_excitation                          # total excitation sigma(T), A^2
res.sigma_ionization                          # ionization sigma(T), A^2 (1e-20 m^2)
res.rates(Te_eV=[2, 5, 10])                   # Maxwellian k(Te), m^3/s
res.excitation.transitions                    # per-channel (W, f, B)
res.save_csv(); res.plot()
```

Per-process entry points with full keyword control: `xsec.excitation_cross_section(...)`
and `xsec.ionization_cross_section(...)` (both accept a label or SMILES and forward
overrides to the solvers).

## Generation pipeline

Cross-section generation now has one explicit path:

```text
label or SMILES
    -> prepare_request()        resolve species, validate grid and process selection
    -> CrossSectionPipeline     merge species defaults with caller overrides
    -> excitation / ionization run on one shared energy grid
    -> CrossSections            assemble curves and calculate Maxwellian rates
    -> save_csv() / plot()      write outputs
```

Use the compact `cross_sections()` function for normal work. Use the staged API when a
caller needs to inspect resolved inputs or execute one solver stage:

```python
from xsec import CrossSectionPipeline

pipeline = CrossSectionPipeline.from_input(
    "CO2",
    processes=("excitation", "ionization"),
    level="hybrid",
    excitation_kwargs={"nstates": 20},
)
print(pipeline.request.species)
print(pipeline.excitation_options())

result = pipeline.run()
result.save_csv()
```

All public entry points use this path, including `python -m xsec`. Invalid energy grids,
process names, and ionization levels are rejected during request preparation, before an
electronic-structure calculation begins.

## Layout

| Path | Role |
|---|---|
| `xsec/` | Main package. `species.py` resolves model inputs; `pipeline.py` validates and orchestrates stages; `result.py` owns assembled curves and output; `__main__.py` is the CLI. |
| `excitation.py` | Excitation physics: BEf-scaled Born (dipole-allowed), numerical GOS Born, Ochkur–Rudge exchange (spin-forbidden triplets), TDDFT electronic structure. |
| `calculate/` | Ionization package, split into `beb.py`, `bed.py`, `gos.py`, and `bed_inputs.py`, with shared molecular setup, aggregation, and model selection. |
| `physconst.py` | Shared physical constants. |
| `rate_coeffs.py` | QMC Maxwellian rate coefficients from tabulated cross sections. |
| `excitation_experiment.py` | Transcribed evaluated (JPCRD) experimental data, state matching, WAPE metrics. |
| `tests/` | Fast and opt-in slow pytest suites only (see below). |
| `scripts/generate/`, `scripts/validation/` | Runnable generation, validation, convergence, and overnight workflows. |
| `scripts/export/`, `scripts/plots/`, `scripts/analysis/` | Export and post-processing commands that consume saved model data. See `scripts/README.md` for the command runbook. |
| `data/` | Loose input files, including experimental swarm data and model excitation dumps. |

Species with curated inputs (experimental geometry + IP, literature oscillator strengths,
per-species refinements): **H2O, CO, CO2, CH4, NO, NO2, N2O, NH3, Xe** — see
`xsec/species.py`. Any other SMILES uses the default ab initio path (RDKit/MMFF geometry,
ΔSCF IP, no literature rescaling). Pass `geom="opt"` to request a
KS/geomeTRIC geometry optimization.

## Tests and validation

```bash
pytest                # fast tier: seconds, no quantum chemistry runs
pytest --runslow      # + live pyscf end-to-end runs (minutes)
```

Verbose output is enabled in `pytest.ini`, so each test is printed with its
`PASSED`, `FAILED`, or `SKIPPED` status while the suite runs.

The suite covers numerical references, algorithmic behavior, pipeline integration, and evaluated data:

**1. Exact/published physics anchors (fast, `tests/test_excitation_benchmarks.py`,
`tests/test_ionization_models.py`)**
- BEf implementation reproduces the **published NIST table** for H(1s→2p)
  (Stone, Kim & Desclaux 2002) to <0.5% at every tabulated energy, peak included.
- The numerical GOS-Born integrator matches the **exact analytic first-Born** H(1s→2p)
  cross section (closed-form GOS) to <1% from threshold to 1 keV.
- Stobbe's exact H(1s) dipole satisfies the **TRK continuum sum rule** (0.4350).
- BED with the exact dipole reproduces the **measured** H ionization peak (~0.6 Å² @ 50 eV).
- RBEB → BEB in the nonrelativistic limit; thresholds are exact zeros; high-energy tails
  follow the **Bethe ln(T)/T law**; the discrete-spectrum dipole reconstruction is verified
  against the continuous truth on hydrogen; the Maxwellian rate integrators reproduce the
  **closed-form** step-function rate.

**2. Algorithmic correctness (fast, `tests/test_state_mapping.py`)**
- The Hungarian state-assignment equals brute force on 200 random instances; degenerate-root
  grouping, literature-f overrides, and the symmetry/polarization-aware experiment-to-model
  state matching are exercised on adversarial synthetic cases.

**3. Pipeline integrity (fast + slow, `tests/test_pipeline.py`)**
- Species resolution (label / SMILES / unknown-SMILES), registry completeness, per-species
  settings actually reaching the solvers, result assembly, CSV/plot round-trip.
- `--runslow`: molecule-in → both-cross-sections-out on H₂, checking thresholds, interior
  peaks, and the known H₂ ionization peak magnitude (0.97 Å² measured).

**4. Acceptance vs evaluated experiment (`tests/test_validation.py`)**
- Reads the per-species CSVs written by `scripts.validation.excitation` and enforces
  named, tunable acceptance bands per channel: Bethe-tail WAPE, peak-height ratio,
  error-bar coverage, and Maxwellian rate-coefficient ratios at Te = 2/5/10 eV.
  Skips cleanly when the validation dataset has not been generated.

Regenerate the validation data (hours, runs the full model on all species):

```bash
python -m scripts.validation.excitation          # all species
python -m scripts.validation.excitation NO CO2    # selected species
pytest tests/test_validation.py -v                # re-check acceptance
```

## Plasma-chemistry export

Convert model cross sections into a plasma-model chemistry config (`[[species]]` +
`[[reactions]]` TOML with `Te_eV,k_m3s` rate-coefficient CSVs):

```bash
python -m xsec.chemistry all            # every registry species -> chemistry/
python -m xsec.chemistry CO2 N2O        # a subset
```

Per species this auto-discovers existing model output (harness/driver excitation CSVs,
pipeline ionization CSVs, and **elastic** cross sections from LXCat-format sets), computes
a missing ionization curve at `--ion-level` (BEB default — one cheap SCF, cached in
`results/<label>/` so it never recomputes), and writes each species' TOML and rate tables
together in a molecule folder such as `chemistry/CO2/` or `chemistry/H/`. A
multi-species run also writes `chemistry/chemistry.toml`, whose
rate-file paths point into those species folders.

Registry species use their short label for the folder name. For an arbitrary SMILES,
`--name` sets both its readable name and output folder:

    python -m xsec.chemistry "C1=CC=CC=C1" --name benzene --compute-missing

Only current, label-keyed pipeline filenames are auto-discovered. An optional
``--config path.toml`` file can supply ``[defaults]`` and
``[species.<label>]`` overrides for flow rates, temperatures, maximum charge,
and LXCat elastic sources.

Species without an excitation CSV get an ionization-only file unless `--compute-missing`
runs the full excitation model. Explicit inputs are also supported for one molecule:

```bash
python -m xsec.chemistry CO2 \
    --from-excitation "validation_data/excitation data/CO2_excitation.csv" \
    --from-ionization results/CO2/ionization_cross_sections.csv \
    --te 1:60:60 --flow-rate 5e-6 --temperature 500 --outdir chemistry
```

Excitation channels are lumped into one entry with the rate-weighted mean threshold as
`energy_eV` by default; `--per-channel` writes one entry per channel with its true
threshold. Elastic and dissociation are outside the model's scope (the TOML carries a
commented elastic stub — supply that file from an LXCat base set). API:
`xsec.export_chemistry(...)`.

## Notes

- **Units**: cross sections in Å² (= 1e-20 m² = 1e-16 cm²), energies in eV, rates in m³/s.
- The model is **predictive, not calibrated**, with documented refinements recorded in
  `xsec/species.py`: the CO triplet near-threshold boost (calibrated on the a³Π deficit)
  and reference oscillator-strength rescaling (Kim's BEf prescription), including effective
  band normalization when evaluated data cover only a truncated vibrational manifold.
- First-order theories: no near-threshold resonances; Ochkur–Rudge triplet peaks are
  expected ~2–3× low (the acceptance bands in the tests account for this).
- Required Python packages are listed in `requirements.txt`.
- Optional `geometric` enables ab initio geometry refinement for non-registry
  SMILES; optional `bolos` enables the swarm checks.
