# TopoEpi-ODE-X v2: rebuilt after the JOBCR rejection (JOBCR-D-26-00436R1, 1 Nov 2026)

## What changed and why

| Reviewer problem | v1 (rejected) | v2 |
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
`RESULTS.md` and out-of-fold / external predictions in `predictions/`.

## Reproduce every number

```
py -3.12 run.py                                   # full run -> <run_dir>
py -3.12 interpret.py <run_dir>                   # latent-space interpretation
py -3.12 check_independence.py <run_dir>          # GSE16134 duplicate check
py -3.12 manuscript/build_manuscript.py <run_dir> # manuscript + figures from the JSON files
py -3.12 manuscript/build_supplement.py <run_dir> # Supporting Information: Figure S1, Tables S1–S3 (S3 = TRIPOD+AI)
py -3.12 manuscript/build_tripod.py               # Table S3 on its own, if the journal wants a separate checklist file
```

Data: NCBI GEO GSE10334, GSE16134, GSE173078, GSE223924, GSE23586. Licence: MIT.
