"""What do the topology module and the neural ODE do to the data? (interpretation, not accuracy)

For out-of-fold development samples (5-fold patient-grouped CV, repeat 0, the tuned
hyperparameters from the main run) and for the pooled external cohorts (final model):
  1. class separation (silhouette, Diseased vs Healthy) at each stage:
     input genes -> fused latent -> topology latent -> ODE start -> ODE end
  2. neighbourhood retention of the topology module (share of 15 nearest neighbours kept)
  3. the ODE flow: AUROC of the classifier head applied at every integration step, and the
     length of each site's latent trajectory by class (Mann-Whitney)
Writes <run_dir>/interpretation.json.   py -3.12 interpret.py <run_dir>
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from topoepi_v2 import data as dmod          # noqa: E402
from topoepi_v2 import pipeline as P         # noqa: E402


def knn_retention(a, b, k=15):
    k = min(k, len(a) - 1)
    na = NearestNeighbors(n_neighbors=k + 1).fit(a).kneighbors(return_distance=False)[:, 1:]
    nb = NearestNeighbors(n_neighbors=k + 1).fit(b).kneighbors(return_distance=False)[:, 1:]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(na, nb)]))


@torch.no_grad()
def representations(models, Xe, Xc):
    """Average each representation over the seed ensemble (same architecture, aligned by sample)."""
    reps = {}
    for m in models:
        m.eval()
        o = m(torch.as_tensor(Xe), torch.as_tensor(Xc))
        traj = o["traj"]                                   # (steps+1, n, d)
        step_p = torch.stack([F.softmax(m.cls(traj[t]), -1)[:, 1] for t in range(traj.shape[0])])
        cur = {"z_fused": o["z_fused"].numpy(), "z_topo": o["z_topo"].numpy(),
               "ode_start": traj[0].numpy(), "ode_end": traj[-1].numpy(),
               "traj_len": (traj[1:] - traj[:-1]).norm(dim=-1).sum(0).numpy(),
               "step_p": step_p.numpy()}
        for k, v in cur.items():
            reps.setdefault(k, []).append(v)
    out = {k: np.mean(v, axis=0) for k, v in reps.items() if k in ("traj_len", "step_p")}
    out.update({k: v for k, v in reps.items() if k not in ("traj_len", "step_p")})  # per-seed latents
    return out


def job(args):
    cfg, Dtr, Xe, Xc, seed = args
    torch.set_num_threads(1)
    models = P.fit_models(cfg, Dtr, seed)
    return representations(models, Xe, Xc)


def analyse(X_in, reps, y):
    res = {"silhouette": {"input_genes": float(silhouette_score(X_in, y))}}
    for k in ("z_fused", "z_topo", "ode_start", "ode_end"):
        res["silhouette"][k] = float(np.mean([silhouette_score(z, y) for z in reps[k]]))
    res["topology_knn_retention_k15"] = float(np.mean([knn_retention(a, b) for a, b in zip(reps["z_fused"], reps["z_topo"])]))
    res["input_to_topology_knn_retention_k15"] = float(np.mean([knn_retention(X_in, b) for b in reps["z_topo"]]))
    res["auroc_by_ode_step"] = [float(roc_auc_score(y, p)) for p in reps["step_p"]]
    tl = reps["traj_len"]
    u = mannwhitneyu(tl[y == 1], tl[y == 0])
    res["trajectory_length"] = {"diseased_median": float(np.median(tl[y == 1])),
                                "healthy_median": float(np.median(tl[y == 0])),
                                "auroc_as_score": float(roc_auc_score(y, tl)), "mannwhitney_p": float(u.pvalue)}
    p0, pT = reps["step_p"][0], reps["step_p"][-1]
    res["mean_abs_prob_shift_by_flow"] = float(np.mean(np.abs(pT - p0)))
    res["sites_reclassified_by_flow"] = int(np.sum((p0 >= 0.5) != (pT >= 0.5)))
    res["n"] = int(len(y))
    return res


def main(run_dir):
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config_resolved.yaml"), encoding="utf-8"))
    metrics = json.load(open(os.path.join(run_dir, "metrics.json")))
    dev, exts = cfg["data"]["development"], cfg["data"]["external"]
    mats, _ = dmod.build_matrices(cfg, [dev] + exts)
    D = {k: mats[dev][k] for k in ("Xe", "Xc", "y")}
    D["groups"] = np.asarray(mats[dev]["groups"])
    seed0 = int(cfg["cv"]["seed"])
    splits = P.outer_splits(D["y"], D["groups"], int(cfg["cv"]["outer_folds"]), seed0)   # repeat 0
    jobs = []
    for f, (tr, te) in enumerate(splits):
        c = P.with_overrides(cfg, metrics["search"][f"r0f{f}"]["best"])
        jobs.append((c, P.subset(D, tr), D["Xe"][te], D["Xc"][te], seed0 + f))
    Ee = np.vstack([mats[n]["Xe"] for n in exts]); Ec = np.vstack([mats[n]["Xc"] for n in exts])
    ye = np.concatenate([mats[n]["y"] for n in exts])
    cfin = P.with_overrides(cfg, metrics["search"]["final"]["best"])
    jobs.append((cfin, D, Ee, Ec, seed0 + 7))
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(job, jobs))

    # pool out-of-fold development representations (per seed, then per stage)
    te_all = np.concatenate([te for _, te in splits])
    n_seeds = len(res[0]["z_fused"])
    oof = {}
    for k in ("z_fused", "z_topo", "ode_start", "ode_end"):
        # standardise within fold so folds trained separately share a scale
        per_seed = []
        for s in range(n_seeds):
            parts = [(r[k][s] - r[k][s].mean(0)) / (r[k][s].std(0) + 1e-8) for r in res[:-1]]
            per_seed.append(np.vstack(parts))
        oof[k] = per_seed
    oof["traj_len"] = np.concatenate([r["traj_len"] for r in res[:-1]])
    # folds were tuned to different numbers of ODE steps: pool the start and end of the flow only
    oof["step_p"] = np.concatenate([r["step_p"][[0, -1]] for r in res[:-1]], axis=1)
    y_oof = D["y"][te_all]
    X_oof = np.hstack([D["Xe"], D["Xc"]])[te_all]

    out = {"development_oof": analyse(X_oof, oof, y_oof),
           "external_pooled": analyse(np.hstack([Ee, Ec]), res[-1], ye),
           "note": "silhouette: -1..1, higher = Diseased and Healthy sites better separated; "
                   "knn_retention: share of each site's 15 nearest neighbours preserved; "
                   "auroc_by_ode_step: classifier head applied at each ODE integration step (step 0 = before the flow)"}
    json.dump(out, open(os.path.join(run_dir, "interpretation.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
