"""TopoEpi-ODE-X v2 — one command runs search, CV, ablations, baselines, external validation.

  py -3.12 run.py                         full run with config.yaml
  py -3.12 run.py --smoke                 tiny fast check of the whole pipeline
  py -3.12 run.py --set train.max_epochs=200 --set model.ode.solver=rk4
Outputs: <paths.runs_dir>/<timestamp>/  metrics.json, predictions/*.csv, RESULTS.md, config_resolved.yaml
All numbers in RESULTS.md are generated from metrics.json; nothing is typed by hand.
"""
import argparse
import copy
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from topoepi_v2 import data as dmod                     # noqa: E402
from topoepi_v2 import metrics as M                     # noqa: E402
from topoepi_v2 import pipeline as P                    # noqa: E402

MAIN = "TopoEpi-ODE-X"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    ap.add_argument("--set", action="append", default=[], help="dotted.key=value (YAML-parsed value)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", default=None, help="existing run folder: reuse its config and finished jobs")
    return ap.parse_args()


def smoke(cfg):
    cfg["cv"].update(outer_folds=3, repeats=1)
    cfg["search"].update(n_trials=2, inner_folds=2)
    cfg["train"].update(max_epochs=8, patience=3, seeds=[11])
    cfg["evaluation"].update(bootstrap=200, histone_permutation_repeats=2)
    cfg["ablations"] = {k: cfg["ablations"][k] for k in ["no_ode", "histone_only"]}
    cfg["baselines"] = ["logreg"]
    cfg["paths"]["runs_dir"] = cfg["paths"]["runs_dir"] + "_smoke"


def to_dataset(mats, name):
    m = mats[name]
    return {"Xe": m["Xe"], "Xc": m["Xc"], "y": m["y"], "groups": np.asarray(m["groups"])}


CACHE = {"dir": None}


TAG_POS = {"search": 2, "model folds": 4, "baseline folds": 4, "final models": 3, "final baselines": 3}


def _key(job, label):
    tag = job[TAG_POS[label]]
    return "_".join(map(str, tag if isinstance(tag, tuple) else (tag,)))


def run_pool(fn, jobs, workers, label):
    """Runs jobs in parallel; every finished job is saved, so a killed run can be resumed
    with --resume <run_dir> and only the unfinished jobs are recomputed."""
    # The cache holds only pickles written by this pipeline into its own run folder (trusted).
    import pickle
    from concurrent.futures import as_completed
    t0 = time.time()
    cdir = os.path.join(CACHE["dir"], "cache", label.replace(" ", "_"))
    os.makedirs(cdir, exist_ok=True)
    done, todo = {}, []
    for j in jobs:
        k = _key(j, label)
        fp = os.path.join(cdir, k + ".pkl")
        if os.path.exists(fp):
            done[k] = pickle.load(open(fp, "rb"))
        else:
            todo.append((k, j))
    if done:
        print(f"  [{label}] {len(done)} job(s) restored from cache", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, j): k for k, j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            k = futs[fu]
            r = fu.result()
            pickle.dump(r, open(os.path.join(cdir, k + ".pkl"), "wb"))
            done[k] = r
            if i == len(todo) or i % max(1, len(todo) // 10) == 0:
                print(f"  [{label}] {i}/{len(todo)} done  ({time.time() - t0:.0f}s)", flush=True)
    return [done[_key(j, label)] for j in jobs]


def main():
    a = parse()
    cfg_path = os.path.join(a.resume, "config_resolved.yaml") if a.resume else a.config
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    for s in a.set:
        k, v = s.split("=", 1)
        P.set_path(cfg, k, yaml.safe_load(v))
    if a.smoke and not a.resume:
        smoke(cfg)
    run_dir = a.resume or os.path.join(cfg["paths"]["runs_dir"], time.strftime("%Y%m%d_%H%M%S"))
    CACHE["dir"] = run_dir
    os.makedirs(os.path.join(run_dir, "predictions"), exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(run_dir, "config_resolved.yaml"), "w"), sort_keys=False)
    print(f"Run folder: {run_dir}", flush=True)

    dev_name, ext_names = cfg["data"]["development"], list(cfg["data"]["external"])
    seed0 = int(cfg["cv"]["seed"])
    ev = cfg["evaluation"]

    # ---------------- variants and their feature matrices
    variants = {MAIN: {}}
    variants.update(cfg["ablations"])
    mats_cache, info_cache = {}, {}
    vcfg = {}
    for v, ov in variants.items():
        c = P.with_overrides(cfg, ov)
        vcfg[v] = c
        key = P.branch_key(c)
        if key not in mats_cache:
            mats_cache[key], info_cache[key] = dmod.build_matrices(c, [dev_name] + ext_names)
    main_key = P.branch_key(vcfg[MAIN])
    info = info_cache[main_key]
    print(f"Features: histone-proxy {info['n_epi']} genes, inflam/osteo {info['n_clin']} genes", flush=True)
    for n, cv in info["coverage"].items():
        print(f"  {n}: {cv}", flush=True)

    Ddev = to_dataset(mats_cache[main_key], dev_name)
    y, groups = Ddev["y"], Ddev["groups"]
    splits = {r: P.outer_splits(y, groups, int(cfg["cv"]["outer_folds"]), seed0 + 100 * r)
              for r in range(int(cfg["cv"]["repeats"]))}
    for r, sp in splits.items():   # sanity: no patient in both train and test
        for tr, te in sp:
            assert not set(groups[tr]) & set(groups[te]), "patient leak"

    # ---------------- 1. hyperparameter search (per outer fold, plus once on all development data)
    search_jobs = []
    if cfg["search"]["enabled"]:
        for r, sp in splits.items():
            for f, (tr, te) in enumerate(sp):
                search_jobs.append((cfg, P.subset(Ddev, tr), f"r{r}f{f}", seed0 + 1000 * r + f))
        search_jobs.append((cfg, Ddev, "final", seed0 + 99))
        print(f"\n[1/3] Hyperparameter search: {len(search_jobs)} searches x {cfg['search']['n_trials']} trials", flush=True)
        sres = {s["tag"]: s for s in run_pool(P.job_search, search_jobs, a.workers, "search")}
    else:
        sres = {t: {"tag": t, "best": {}, "best_score": None, "trials": []}
                for t in [f"r{r}f{f}" for r in splits for f in range(len(splits[r]))] + ["final"]}

    # ---------------- 2. cross-validated model variants + baselines on identical folds
    print(f"\n[2/3] Cross-validation: {len(variants)} model variants + {len(cfg['baselines'])} baselines", flush=True)
    mjobs, bjobs = [], []
    for v in variants:
        Dv = to_dataset(mats_cache[P.branch_key(vcfg[v])], dev_name)
        for r, sp in splits.items():
            for f, (tr, te) in enumerate(sp):
                c = P.with_overrides(P.with_overrides(cfg, sres[f"r{r}f{f}"]["best"]), variants[v])
                perm = int(ev["histone_permutation_repeats"]) if v == MAIN else 0
                mjobs.append((c, Dv, tr, te, (v, r, f), seed0 + 1000 * r + f, perm))
    for b in cfg["baselines"]:
        for r, sp in splits.items():
            for f, (tr, te) in enumerate(sp):
                bjobs.append((b, Ddev, tr, te, (b, r, f), seed0 + r, int(cfg["search"]["inner_folds"])))
    mres = run_pool(P.job_model_fold, mjobs, a.workers, "model folds")
    bres = run_pool(P.job_baseline_fold, bjobs, a.workers, "baseline folds")

    R = int(cfg["cv"]["repeats"])
    oof = {}
    for res in mres + bres:
        name, r, f = res["tag"]
        oof.setdefault(name, np.full((R, len(y)), np.nan))
        oof[name][r, res["test_idx"]] = res["proba"]

    # ---------------- 3. final fits on all development data -> external cohorts
    print("\n[3/3] Final fits on all development data, external validation", flush=True)
    fjobs, fbjobs = [], []
    for v in variants:
        mats = mats_cache[P.branch_key(vcfg[v])]
        Dv = to_dataset(mats, dev_name)
        ext = {n: to_dataset(mats, n) for n in ext_names}
        c = P.with_overrides(P.with_overrides(cfg, sres["final"]["best"]), variants[v])
        perm = int(ev["histone_permutation_repeats"]) if v == MAIN else 0
        fjobs.append((c, Dv, ext, v, seed0 + 7, perm))
    ext_main = {n: to_dataset(mats_cache[main_key], n) for n in ext_names}
    for b in cfg["baselines"]:
        fbjobs.append((b, Ddev, ext_main, b, seed0 + 7, int(cfg["search"]["inner_folds"])))
    fres = {r["tag"]: r for r in run_pool(P.job_final_model, fjobs, a.workers, "final models")}
    fbres = {r["tag"]: r for r in run_pool(P.job_final_baseline, fbjobs, a.workers, "final baselines")}

    # ---------------- metrics
    nb = int(ev["bootstrap"])
    bins = int(ev["ece_bins"])
    out = {"run_dir": run_dir, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
           "data": info, "design": {
               "endpoint": "clinical site status (Diseased vs Healthy), binary",
               "development": dev_name, "external": ext_names,
               "cv": f"{cfg['cv']['outer_folds']}-fold patient-grouped stratified CV x {R} repeats",
               "cv_threshold": 0.5, "external_threshold": "Youden on development OOF (main model / each baseline)",
               "bootstrap": f"patient-clustered, {nb} resamples"},
           "search": {t: {"best": s["best"], "best_inner_auroc": s["best_score"]} for t, s in sres.items()},
           "cv": {}, "cv_paired_vs_main": {}, "external": {}, "external_paired_vs_main": {},
           "histone_permutation": {}}

    mean_oof = {k: np.nanmean(v, axis=0) for k, v in oof.items()}
    for name, mat in oof.items():
        per_rep = [M.point_metrics(mat[r], y, 0.5, bins) for r in range(R)]
        pm = M.point_metrics(mean_oof[name], y, 0.5, bins)
        out["cv"][name] = {
            "kind": "model" if name in variants else "baseline",
            "pooled": pm,
            "ci": M.bootstrap_ci(mean_oof[name], y, groups, 0.5, nb, seed0, bins),
            "per_repeat_auroc": [m["AUROC"] for m in per_rep],
            "auroc_mean_sd": [float(np.mean([m["AUROC"] for m in per_rep])),
                              float(np.std([m["AUROC"] for m in per_rep]))],
        }
        if name != MAIN:
            out["cv_paired_vs_main"][name] = M.paired_delta_auroc(mean_oof[MAIN], mean_oof[name], y, groups, nb, seed0)

    perm_cv = [x for res in mres if res["tag"][0] == MAIN and res["perm_auc"] for x in [res]]
    if perm_cv:
        drops = []
        for res in perm_cv:
            te = res["test_idx"]
            base = M.point_metrics(res["proba"], y[te], 0.5, bins)["AUROC"]
            drops.append(base - float(np.mean(res["perm_auc"])))
        out["histone_permutation"]["cv_mean_auroc_drop"] = [float(np.mean(drops)), float(np.std(drops))]

    thr = {name: M.youden_threshold(mean_oof[name], y) for name in mean_oof}
    ext_all = {**{k: v["proba"] for k, v in fres.items()}, **{k: v["proba"] for k, v in fbres.items()}}
    for n in ext_names:
        E = ext_main[n]
        out["external"][n] = {}
        out["external_paired_vs_main"][n] = {}
        for name, pr in ext_all.items():
            p = pr[n]
            out["external"][n][name] = {"metrics": M.point_metrics(p, E["y"], thr[name], bins),
                                        "ci": M.bootstrap_ci(p, E["y"], E["groups"], thr[name], nb, seed0, bins)}
            if name != MAIN and len(np.unique(E["y"])) == 2:
                out["external_paired_vs_main"][n][name] = M.paired_delta_auroc(
                    ext_all[MAIN][n], p, E["y"], E["groups"], nb, seed0)
        if fres[MAIN]["perm_auc"].get(n):
            base = out["external"][n][MAIN]["metrics"]["AUROC"]
            out["histone_permutation"][n] = {"auroc": base, "permuted_mean": float(np.mean(fres[MAIN]["perm_auc"][n])),
                                             "drop": base - float(np.mean(fres[MAIN]["perm_auc"][n]))}

    # pooled external (all external cohorts together; each already harmonised within itself)
    yp = np.concatenate([ext_main[n]["y"] for n in ext_names])
    gp = np.concatenate([np.array([f"{n}:{g}" for g in ext_main[n]["groups"]]) for n in ext_names])
    out["external"]["POOLED"] = {}
    out["external_paired_vs_main"]["POOLED"] = {}
    for name, pr in ext_all.items():
        p = np.concatenate([pr[n] for n in ext_names])
        out["external"]["POOLED"][name] = {"metrics": M.point_metrics(p, yp, thr[name], bins),
                                           "ci": M.bootstrap_ci(p, yp, gp, thr[name], nb, seed0, bins)}
        if name != MAIN:
            pm_ = np.concatenate([ext_all[MAIN][n] for n in ext_names])
            out["external_paired_vs_main"]["POOLED"][name] = M.paired_delta_auroc(pm_, p, yp, gp, nb, seed0)

    out["timing_seconds"] = {"search": sum(s.get("seconds", 0) for s in sres.values()),
                             "model_folds": sum(r["seconds"] for r in mres),
                             "baseline_folds": sum(r["seconds"] for r in bres)}

    # ---------------- save
    pd.DataFrame({"sample": mats_cache[main_key][dev_name]["samples"], "patient": groups, "y": y,
                  **{k: v for k, v in mean_oof.items()}}).to_csv(
        os.path.join(run_dir, "predictions", f"{dev_name}_oof.csv"), index=False)
    for n in ext_names:
        pd.DataFrame({"sample": mats_cache[main_key][n]["samples"], "patient": ext_main[n]["groups"],
                      "y": ext_main[n]["y"], **{k: v[n] for k, v in ext_all.items()}}).to_csv(
            os.path.join(run_dir, "predictions", f"{n}_external.csv"), index=False)
    json.dump(out, open(os.path.join(run_dir, "metrics.json"), "w"), indent=1, default=float)
    from report import write_report
    write_report(run_dir)
    print(f"\nDone. metrics.json and RESULTS.md in {run_dir}", flush=True)


if __name__ == "__main__":
    main()
