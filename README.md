# TopoEpi-ODE-X v2: histone-mark-associated gene programmes in periodontitis

**Question.** Can gene expression tell diseased from healthy gum tissue across independent studies?

**Answer.** Within one study, yes (AUROC 0.925), but logistic regression did as well (0.923). Results varied across outside cohorts: one was no better than chance (0.472).

![AUROC with confidence intervals for six models in cross-validation and for TopoEpi-ODE-X in four outside cohorts](docs/readme_figure.png)

*Left: six models in cross-validation. Right: TopoEpi-ODE-X on four small outside cohorts. Drawn by `docs/readme_figure.py` from the saved `metrics.json`.*

[Project page](https://pkr2180.github.io/projects/topoepi-ode-x-v2/) · [How to cite](CITATION.cff) · [More projects](https://pkr2180.github.io/projects/)

## What changed and why

| Problem | v1 (earlier version) | v2 |
|---|---|---|
| Features overlapped with the labels | 4-class severity made from 47 INFLAM/OSTEO genes that were also inputs | Label = GEO clinical site status (BoP + PPD>3 mm + CAL>2 mm); no expression is used to make it |
| No patient-level split | sample-level split, 34 patients in train and test | stratified patient-grouped CV (asserted in code), repeated |
| "External" cohort not independent | GSE10334 is mostly the same biopsies as GSE16134 | develop on GSE10334; validate on GSE16134 with its 245 duplicate biopsies removed (30 new patients), plus 3 cohorts from other labs |
| Model not compared fairly | baselines untuned / different folds | 5 baselines tuned by grouped inner CV on identical folds; paired patient-clustered bootstrap ΔAUROC |
| Do ODE / topology / histone proxies add anything? | not tested | 8 ablations on identical folds + histone-block permutation |
| No CIs, not reproducible | — | patient-clustered bootstrap CIs; `metrics.json` + predictions CSVs; RESULTS.md generated from metrics |
| "Progression" claims | Neural ODE described as disease transitions | the ODE is described as a latent-state refiner only; data are cross-sectional |

## Hyperparameters

Every setting is in `config.yaml` (model sizes, dropout, ODE steps/horizon/solver, topology weights,
loss weights, learning rate, seeds, CV, search space, ablations). Change it there, or on the command line:

```
py -3.12 run.py --set model.ode.n_steps=6 --set model.ode.solver=rk4 --set train.max_epochs=200
```

## Run

```
py -3.12 run.py --smoke     # quick check (~10 min)
py -3.12 run.py             # full run
```

Inputs (read only): `F:/perio-omics-journal/data/cohorts` — SHA-256 of each file is recorded in `metrics.json`.
Outputs: `F:/topoepi_v2/runs/<timestamp>/` — `metrics.json`, `RESULTS.md`, `predictions/`, `config_resolved.yaml`.

## Results used in the manuscript

`results/20261217_095004/` holds the run reported in the manuscript (the model cache is omitted):
`metrics.json`, `interpretation.json`, `independence.json`, `GSE16134_duplicate_check.csv`
(which GSE16134 samples were removed as re-profiled GSE10334 biopsies), `config_resolved.yaml`,
`RESULTS.md`, out-of-fold / external predictions in `predictions/`, and the refit outputs
`latent_external.npz`, `logreg_coefficients.csv`, `latent_export.json` (from `latent_export.py`).

## Reproduce every number

```
py -3.12 run.py                                   # full run -> <run_dir>
py -3.12 interpret.py <run_dir>                   # latent-space interpretation
py -3.12 check_independence.py <run_dir>          # GSE16134 duplicate check
py -3.12 latent_export.py <run_dir>               # refit final model: external-site latents + logistic-regression weights
```

Data: NCBI GEO GSE10334, GSE16134, GSE173078, GSE223924, GSE23586. Licence: MIT.
