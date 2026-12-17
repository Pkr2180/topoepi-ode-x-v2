"""Write RESULTS.md from metrics.json only (no hand-typed numbers).  py -3.12 report.py <run_dir>"""
import json
import os
import sys

MAIN = "TopoEpi-ODE-X"


def f(x, d=3):
    return "–" if x is None or x != x else f"{x:.{d}f}"


def ci(c):
    return "–" if not c or c[0] is None else f"{c[0]:.3f}–{c[1]:.3f}"


def pv(p):
    return "–" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def write_report(run_dir):
    m = json.load(open(os.path.join(run_dir, "metrics.json")))
    L = [f"# TopoEpi-ODE-X v2 — results", "",
         f"Generated from `metrics.json` ({m['created']}). Run folder: `{run_dir}`.", "",
         "## Design", ""]
    for k, v in m["design"].items():
        L.append(f"- **{k}**: {v}")
    L.append(f"- **label**: {m['data']['label_definition']}")
    L.append(f"- **features**: {m['data']['n_epi']} histone-proxy genes, {m['data']['n_clin']} inflammatory/osteoclast genes")
    L += ["", "| Cohort | Sites | Diseased | Healthy | Patients | Histone genes present | Inflam/osteo genes present |",
          "|---|---|---|---|---|---|---|"]
    for n, c in m["data"]["coverage"].items():
        L.append(f"| {n} | {c['n_samples']} | {c['n_diseased']} | {c['n_healthy']} | {c['n_patients']} | "
                 f"{c['epi_genes_present']}/{m['data']['n_epi']} | {c['clin_genes_present']}/{m['data']['n_clin']} |")

    L += ["", "## Development cohort: patient-grouped cross-validation", "",
          "| Model | Kind | AUROC (95% CI) | AUROC mean±SD over repeats | AUPRC | Brier | ECE | Bal. acc | ΔAUROC main − this (95% CI) | p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(m["cv"], key=lambda k: (k != MAIN, m["cv"][k]["kind"], -m["cv"][k]["pooled"]["AUROC"]))
    for k in order:
        r = m["cv"][k]
        pd_ = m["cv_paired_vs_main"].get(k)
        L.append(f"| {k} | {r['kind']} | {f(r['pooled']['AUROC'])} ({ci(r['ci']['AUROC'])}) | "
                 f"{f(r['auroc_mean_sd'][0])}±{f(r['auroc_mean_sd'][1])} | {f(r['pooled']['AUPRC'])} | "
                 f"{f(r['pooled']['Brier'])} | {f(r['pooled']['ECE'])} | {f(r['pooled']['BalancedAcc'])} | "
                 f"{'–' if not pd_ else f(pd_['delta']) + ' (' + ci(pd_['ci']) + ')'} | {pv(pd_['p']) if pd_ else '–'} |")

    for n, rows in m["external"].items():
        L += ["", f"## External: {n}", "",
              "| Model | AUROC (95% CI) | AUPRC | Brier | Sens | Spec | ΔAUROC main − this (95% CI) | p |",
              "|---|---|---|---|---|---|---|---|"]
        for k in sorted(rows, key=lambda k: (k != MAIN, -(rows[k]["metrics"]["AUROC"] or 0))):
            r = rows[k]["metrics"]
            pd_ = m["external_paired_vs_main"].get(n, {}).get(k)
            L.append(f"| {k} | {f(r['AUROC'])} ({ci(rows[k]['ci']['AUROC'])}) | {f(r['AUPRC'])} | {f(r['Brier'])} | "
                     f"{f(r['Sensitivity'])} | {f(r['Specificity'])} | "
                     f"{'–' if not pd_ else f(pd_['delta']) + ' (' + ci(pd_['ci']) + ')'} | {pv(pd_['p']) if pd_ else '–'} |")

    L += ["", "## Does the model use the histone-proxy block?", "",
          "AUROC drop when the histone-proxy features are shuffled across samples at test time:", ""]
    for k, v in m["histone_permutation"].items():
        if k == "cv_mean_auroc_drop":
            L.append(f"- Development CV: mean drop {f(v[0])} (SD {f(v[1])})")
        else:
            L.append(f"- {k}: AUROC {f(v['auroc'])} → {f(v['permuted_mean'])} (drop {f(v['drop'])})")
    L += ["", "## Hyperparameters chosen on all development data", "",
          f"```\n{json.dumps(m['search'].get('final', {}), indent=1)}\n```", "",
          "## Reading guide", "",
          "- ΔAUROC > 0 means the main TopoEpi-ODE-X model is better than that row; a CI crossing 0 means no clear difference.",
          "- Ablation rows remove one component from the tuned main model on identical folds; if removing the ODE or the",
          "  topology module does not lower AUROC, that component is not contributing.",
          "- External cohorts are small (GSE23586: 6 sites); their CIs are wide. POOLED combines all external cohorts.",
          "- The data are cross-sectional: nothing here measures disease progression over time.", ""]
    open(os.path.join(run_dir, "RESULTS.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    write_report(sys.argv[1])
