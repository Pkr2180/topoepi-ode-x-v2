"""Draw docs/readme_figure.png from the saved results/*/metrics.json (no model is re-run)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "text.color": "#191919", "axes.labelcolor": "#444444",
                     "xtick.color": "#444444", "ytick.color": "#191919", "svg.fonttype": "none"})
BLUE, GREY = "#257de0", "#8a8a8a"
ROOT = Path(__file__).resolve().parents[1]

m = json.loads(next(ROOT.glob("results/*/metrics.json")).read_text(encoding="utf-8"))
names = {"TopoEpi-ODE-X": "TopoEpi-ODE-X", "logreg": "Logistic regression", "svm_rbf": "SVM (RBF)", "xgboost": "XGBoost",
         "random_forest": "Random forest", "mlp": "MLP"}


def find_ci(d):
    """Return the AUROC confidence interval stored next to the pooled metrics."""
    for k, v in d.items():
        if "ci" in k.lower():
            v = v["AUROC"] if isinstance(v, dict) and "AUROC" in v else v
            return v["ci"] if isinstance(v, dict) else v
    raise KeyError(list(d))


def row(d):
    return (d.get("pooled") or d["metrics"])["AUROC"], find_ci(d)


fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
left = [(names[k], *row(m["cv"][k])) for k in names]
sites = {"GSE16134_indep": 65, "GSE173078": 24, "GSE223924": 20, "GSE23586": 6}
right = [(f"{k.replace('_indep', ' (new patients)')}, {n} sites", *row(m["external"][k]["TopoEpi-ODE-X"])) for k, n in sites.items()]
for a, rows, title in ((ax[0], left, "Cross-validation: simple models do as well"),
                       (ax[1], right, "Outside cohorts: results vary")):
    for i, (n, v, (lo, hi)) in enumerate(rows):
        c = BLUE if a is ax[1] or i == 0 else GREY
        a.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round")
        a.plot(v, i, "o", color=c, ms=8, mec="white", mew=1.5)
        a.text(1.03, i, f"{v:.3f}", va="center", fontsize=10)
    a.set_yticks(range(len(rows)), [r[0] for r in rows])
    a.invert_yaxis()
    a.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
    a.set_xlabel("AUROC (95% CI)")
    a.tick_params(length=0)
    a.grid(axis="x", color="#e8e8e8")
    a.set_axisbelow(True)
ax[0].set_xlim(0.8, 1.02)
ax[1].set_xlim(0.2, 1.02)
ax[1].axvline(0.5, color="#666666", lw=1, ls="--")
ax[1].text(0.49, 2.5, "chance", fontsize=9, color="#666666", ha="right", va="center")
fig.tight_layout(w_pad=3)
fig.savefig(ROOT / "docs/readme_figure.png", dpi=170, facecolor="white")
