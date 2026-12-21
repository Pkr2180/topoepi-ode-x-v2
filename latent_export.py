"""Export what the figures need that the main run did not store.

1. Refits the final TopoEpi-ODE-X model (same configuration and seed as run.py) on the whole
   development cohort and saves, for every external site (never used in training), its
   representation at four stages: input genes, fused latent, topology latent, end of the ODE flow.
   The refit's external probabilities are compared with the stored predictions as a
   reproducibility check (written to latent_export.json).
2. Refits the final logistic regression (stored hyperparameters) and saves its coefficients,
   which are on the per-cohort z-scored genes, so they are comparable across genes.

  py -3.12 latent_export.py <run_dir>   ->  <run_dir>/latent_external.npz, logreg_coefficients.csv,
                                            latent_export.json
"""
import json
import os
import pickle  # only reads pickles this pipeline wrote into its own run folder (trusted)
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from topoepi_v2 import data as dmod          # noqa: E402
from topoepi_v2 import pipeline as P         # noqa: E402
from interpret import representations       # noqa: E402


def main(run_dir):
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config_resolved.yaml"), encoding="utf-8"))
    metrics = json.load(open(os.path.join(run_dir, "metrics.json")))
    dev, exts = cfg["data"]["development"], cfg["data"]["external"]
    mats, info = dmod.build_matrices(cfg, [dev] + exts)
    D = {k: mats[dev][k] for k in ("Xe", "Xc", "y")}
    D["groups"] = np.asarray(mats[dev]["groups"])
    seed0 = int(cfg["cv"]["seed"])

    # 1. final model, external representations
    torch.set_num_threads(4)
    cfin = P.with_overrides(cfg, metrics["search"]["final"]["best"])
    models = P.fit_models(cfin, D, seed0 + 7)
    Ee = np.vstack([mats[n]["Xe"] for n in exts]); Ec = np.vstack([mats[n]["Xc"] for n in exts])
    ye = np.concatenate([mats[n]["y"] for n in exts])
    cohort = np.concatenate([[n] * len(mats[n]["y"]) for n in exts])
    reps = representations(models, Ee, Ec)
    p_refit = reps["step_p"][-1]
    stored = pickle.load(open(os.path.join(run_dir, "cache", "final_models", "TopoEpi-ODE-X.pkl"), "rb"))["proba"]
    p_stored = np.concatenate([stored[n] for n in exts])
    np.savez_compressed(os.path.join(run_dir, "latent_external.npz"),
                        input_genes=np.hstack([Ee, Ec]),
                        z_fused=reps["z_fused"][0], z_topo=reps["z_topo"][0],
                        ode_end=reps["ode_end"][0], y=ye, cohort=cohort, p=p_refit,
                        step_p=reps["step_p"])

    # 2. logistic regression coefficients
    params = pickle.load(open(os.path.join(run_dir, "cache", "final_baselines", "logreg.pkl"), "rb"))["params"]
    lr = LogisticRegression(max_iter=5000, class_weight="balanced", **params)
    lr.fit(np.hstack([D["Xe"], D["Xc"]]), D["y"])
    genes = info["epi_genes"] + info["clin_genes"]
    block = ["histone-mark-associated"] * len(info["epi_genes"]) + ["inflammatory/osteoclast"] * len(info["clin_genes"])
    coef = pd.DataFrame({"gene": genes, "block": block, "coefficient": lr.coef_[0]})
    coef["abs"] = coef.coefficient.abs()
    coef.sort_values("abs", ascending=False).drop(columns="abs").to_csv(
        os.path.join(run_dir, "logreg_coefficients.csv"), index=False)
    lr_ext = lr.predict_proba(np.hstack([Ee, Ec]))[:, 1]
    lr_stored = np.concatenate([pickle.load(open(os.path.join(run_dir, "cache", "final_baselines", "logreg.pkl"),
                                                 "rb"))["proba"][n] for n in exts])

    out = {"logreg_params": params,
           "refit_external_pooled_auroc": float(roc_auc_score(ye, p_refit)),
           "stored_external_pooled_auroc": float(roc_auc_score(ye, p_stored)),
           "refit_vs_stored_prob_corr": float(np.corrcoef(p_refit, p_stored)[0, 1]),
           "logreg_refit_vs_stored_max_abs_diff": float(np.max(np.abs(lr_ext - lr_stored))),
           "n_external": int(len(ye)),
           "note": "latent_external.npz holds seed-0 latents of the refitted final model for external sites only"}
    json.dump(out, open(os.path.join(run_dir, "latent_export.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
