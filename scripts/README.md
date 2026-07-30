# Runnable workflows

Run commands from the project root with the virtual environment activated. Using
`python -m` keeps imports and output paths consistent.

## Primary cross-section pipeline

```bash
python -m xsec CO2
python -m xsec H2O --process excitation
python -m xsec Xe --process ionization --level bed
```

## Generate model datasets

```bash
python -m scripts.generate.excitation
python -m scripts.generate.excitation H2O CO
```

## Validate models

```bash
pytest
pytest --runslow

python -m scripts.validation.excitation
python -m scripts.validation.ionization
python -m scripts.validation.accuracy
python -m scripts.validation.swarm --selftest
```

Long-running diagnostics and convergence studies:

```bash
python -m scripts.validation.convergence ndiffuse H2O
python -m scripts.validation.no2_spin
python -m scripts.validation.overnight
python -m scripts.validation.plot_overnight
python -m scripts.validation.anion
```

## Export data

```bash
python -m scripts.export.rates --species Xe \
  --exc model_output/data/Xe_excitation.csv --te 1:60:60
python -m scripts.analysis.lxcat_export \
  model_output/data/CO_excitation.csv --species CO
```

## Analyze and plot saved data

```bash
python -m scripts.validation.accuracy
python -m scripts.plots.accuracy_plots
python -m scripts.plots.error_budget
python -m scripts.plots.plot_validation
python -m scripts.plots.base_vs_model --help
python -m scripts.plots.lxcat --help
```

Generated data stays outside the source tree:

| Workflow | Output |
|---|---|
| Generation | `model_output/`, `results/` |
| Validation | `validation_data/`, `validation_plots/`, `swarm_output/` |
| Chemistry export | `chemistry/` |
