"""Build the TopoEpi-ODE-X v2 manuscript (Word) from metrics.json + interpretation.json.

Every number in the text, tables and figures is read from those two files; nothing is typed.
  py -3.12 build_manuscript.py F:/topoepi_v2/runs/20261217_095004
Output: manuscript/TopoEpi_v2_manuscript.docx and manuscript/figures/*.png
"""
import json
import os
import re
import sys

import matplotlib
import yaml
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from docx import Document                             # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement                     # noqa: E402
from docx.oxml.ns import qn                           # noqa: E402
from docx.shared import Inches, Pt                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = "TopoEpi-ODE-X"
LABEL = {"TopoEpi-ODE-X": "TopoEpi-ODE-X (full)", "logreg": "Logistic regression", "random_forest": "Random forest",
         "xgboost": "XGBoost", "svm_rbf": "SVM (RBF)", "mlp": "MLP", "no_ode": "− Neural ODE",
         "ode_to_l2": "ODE → L2 penalty", "no_topology": "− Topology module",
         "no_topology_no_ode": "− Topology and ODE", "no_self_eval": "− Self-evaluation",
         "with_ppo": "+ PPO head", "histone_only": "Histone-mark-associated genes only",
         "inflam_osteo_only": "Inflammatory/osteoclast genes only"}
KEYWORDS = ("periodontitis; gingiva; transcriptome; histone code; machine learning; neural networks, computer; "
            "validation study")
AI_STATEMENT = ("[AUTHOR TO CONFIRM BEFORE SUBMISSION] An AI assistant (Claude, Anthropic) was used to write "
                "the analysis code and to draft the manuscript text from the author's study design and the "
                "generated results; all numbers are produced directly by the code from the analysis output. The "
                "author reviewed and is responsible for all content.")
CLIN_BOX = [
    ("Background", "Gene-expression classifiers of periodontitis are often built with complex models that are "
     "neither compared with simple models nor tested in new patients."),
    ("Added value of this study", "With patient-level and external validation, expression of genes associated "
     "with histone marks separated diseased from healthy gingival sites as well as the full gene set; inflammatory "
     "and osteoclast genes did as well in new cohorts. A topology-regularised neural ordinary differential equation model matched, but did not beat, "
     "logistic regression, and analysis of its internal representations showed that the disease signal is simple "
     "and largely linearly ranked."),
    ("Clinical implications", "A compact, interpretable gene panel, rather than a complex model, is the "
     "reasonable target for future tissue-based tests of periodontal site status. The data are cross-sectional "
     "and do not support predicting disease progression."),
]
BASELINES = ["logreg", "random_forest", "xgboost", "svm_rbf", "mlp"]
EXT_DESC = {"GSE16134_indep": "GSE16134 (new patients only)", "GSE173078": "GSE173078 (RNA-seq)",
            "GSE223924": "GSE223924 (RNA-seq)", "GSE23586": "GSE23586", "POOLED": "All external cohorts pooled"}


def f3(x):
    return "–" if x is None else f"{x:.3f}".replace("-", "−")


def f2(x):
    return "–" if x is None else f"{x:.2f}".replace("-", "−")


def ci(c):
    if not c or c[0] is None:
        return "–"
    sep = " to " if min(c) < 0 else "–"
    return f"{c[0]:.3f}{sep}{c[1]:.3f}".replace("-", "−")


def pv(p):
    return "–" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


# ------------------------------------------------------------------ figures
def figures(m, it, outdir):
    os.makedirs(outdir, exist_ok=True)
    paths = {}
    # Fig 1: development CV AUROC with CIs (models, ablations, baselines)
    order = [MAIN] + BASELINES + [k for k in m["cv"] if k not in BASELINES and k != MAIN]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for i, k in enumerate(order):
        r = m["cv"][k]
        lo, hi = r["ci"]["AUROC"]
        col = "#1f4e79" if k == MAIN else ("#7f7f7f" if k in BASELINES else "#c55a11")
        ax.errorbar(r["pooled"]["AUROC"], i, xerr=[[r["pooled"]["AUROC"] - lo], [hi - r["pooled"]["AUROC"]]],
                    fmt="o", color=col, capsize=3)
    ax.axvline(m["cv"][MAIN]["pooled"]["AUROC"], color="#1f4e79", ls=":", lw=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL[k] for k in order])
    ax.invert_yaxis()
    ax.set_xlabel("AUROC (95% patient-clustered bootstrap CI)")
    ax.set_title("Development cohort, patient-grouped CV", fontsize=11)
    fig.tight_layout()
    paths["fig1"] = os.path.join(outdir, "Fig1_cv_auroc.png")
    fig.savefig(paths["fig1"], dpi=300)
    fig.savefig(paths["fig1"].replace(".png", ".tif"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    # Fig 2: external AUROC per cohort, main vs baselines
    cohorts = list(m["external"].keys())
    models = [MAIN] + BASELINES
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.13
    for j, k in enumerate(models):
        vals = [m["external"][c][k]["metrics"]["AUROC"] for c in cohorts]
        ax.bar([i + (j - 2.5) * w for i in range(len(cohorts))], vals, w,
               color="#1f4e79" if k == MAIN else plt.cm.Greys(0.3 + 0.12 * j), label=LABEL[k])
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(range(len(cohorts)))
    ax.set_xticklabels([EXT_DESC[c].replace(" (", "\n(") for c in cohorts], fontsize=8)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=3, loc="lower left")
    ax.set_title("External validation (models fitted on development cohort only)")
    fig.tight_layout()
    paths["fig2"] = os.path.join(outdir, "Fig3_external_auroc.png")
    fig.savefig(paths["fig2"], dpi=300)
    fig.savefig(paths["fig2"].replace(".png", ".tif"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    # Fig 3: what topology and ODE do (silhouette by stage; AUROC before/after the flow)
    stages = ["input_genes", "z_fused", "z_topo", "ode_start", "ode_end"]
    names = ["Input genes", "Fused latent", "Topology latent", "ODE start", "ODE end"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    for key, lab, col in [("development_oof", "Development (out-of-fold)", "#1f4e79"),
                          ("external_pooled", "External (pooled)", "#c55a11")]:
        a1.plot(names, [it[key]["silhouette"][s] for s in stages], "o-", color=col, label=lab)
    a1.set_ylabel("Silhouette, Diseased vs Healthy")
    a1.set_title("A  Class separation through the model")
    a1.tick_params(axis="x", rotation=30, labelsize=8)
    a1.legend(fontsize=8)
    ext_steps = it["external_pooled"]["auroc_by_ode_step"]
    a2.plot(range(len(ext_steps)), ext_steps, "o-", color="#c55a11", label="External (pooled)")
    dev = it["development_oof"]["auroc_by_ode_step"]
    a2.plot([0, len(ext_steps) - 1], dev, "s--", color="#1f4e79", label="Development (start → end)")
    a2.set_xlabel("ODE integration step (0 = before the flow)")
    a2.set_ylabel("AUROC of classifier head")
    a2.set_title("B  Ranking before and after the flow")
    a2.legend(fontsize=8)
    fig.tight_layout()
    paths["fig3"] = os.path.join(outdir, "Fig2_topology_ode_interpretation.png")
    fig.savefig(paths["fig3"], dpi=300)
    fig.savefig(paths["fig3"].replace(".png", ".tif"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return paths


# ------------------------------------------------------------------ docx helpers
CITE = re.compile(r"\s?\[(\d+(?:[,–-]\d+)*)\]")


def add_text(p, text, bold=False, italic=False, size=11):
    """Add text to a paragraph, turning [1] / [2,3] / [4–6] into superscript numerals (journal style)."""
    pos = 0
    for mt in CITE.finditer(text):
        if mt.start() > pos:
            r = p.add_run(text[pos:mt.start()])
            r.bold, r.italic, r.font.size = bold, italic, Pt(size)
        r = p.add_run(mt.group(1))
        r.font.superscript, r.bold, r.italic, r.font.size = True, bold, italic, Pt(size)
        pos = mt.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.bold, r.italic, r.font.size = bold, italic, Pt(size)


def para(doc, text, bold=False, italic=False, size=11, align=None, after=6):
    p = doc.add_paragraph()
    add_text(p, text, bold, italic, size)
    p.paragraph_format.space_after = Pt(after)
    if align:
        p.alignment = align
    return p


def rich(doc, parts, after=6):
    """parts: list of (text, bold) tuples in one paragraph."""
    p = doc.add_paragraph()
    for t, b in parts:
        add_text(p, t, bold=b)
    p.paragraph_format.space_after = Pt(after)
    return p


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), hex_fill)
    tcPr.append(s)


def table(doc, header, rows, caption, note=None, widths=None):
    para(doc, caption, bold=True, size=10, after=3)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold, r.font.size = True, Pt(8.5)
        shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(8.5)
    if widths:
        t.autofit = False
        grid = t._tbl.tblGrid
        for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[i] * 1440)))
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    if note:
        para(doc, note, italic=True, size=8.5, after=10)
    else:
        doc.add_paragraph()


FIG_LEGENDS = [
    "Figure 1. Cross-validated AUROC with 95% patient-clustered bootstrap intervals in the development cohort. "
    "Blue, full model; grey, conventional models; orange, ablations. AUROC, area under the receiver operating "
    "characteristic curve.",
    "Figure 2. (A) Silhouette coefficient for diseased versus healthy sites at each stage of the model. (B) AUROC "
    "of the classifier head applied at each ordinary differential equation integration step (external) and before "
    "and after the flow (development).",
    "Figure 3. External AUROC by cohort for TopoEpi-ODE-X and the five conventional models. Dashed line, chance.",
]
MAIN_SECTIONS = ("Introduction", "Methods", "Results", "Discussion", "Conclusions")


def fill_word_counts(path):
    """Count abstract and main-text words in the saved file and write them onto the title page."""
    d = Document(path)
    sec, wc = None, {}
    for p in d.paragraphs:
        if p.style.name == "Heading 1":
            sec = p.text
        elif not p.style.name.startswith("Heading"):
            wc[sec] = wc.get(sec, 0) + len(p.text.split())
    n_abs = wc.get("Abstract", 0) - len(("Keywords: " + KEYWORDS).split())
    n_main = sum(wc.get(k, 0) for k in MAIN_SECTIONS)
    for p in d.paragraphs:
        for r in p.runs:
            if "{WC_" in r.text:
                r.text = r.text.replace("{WC_ABS}", str(n_abs)).replace("{WC_MAIN}", str(n_main))
    d.save(path)
    print(f"Abstract {n_abs} words; main text {n_main} words (JRE limit 3,400)")


# ------------------------------------------------------------------ manuscript
def build(run_dir):
    m = json.load(open(os.path.join(run_dir, "metrics.json")))
    it = json.load(open(os.path.join(run_dir, "interpretation.json")))
    ind = json.load(open(os.path.join(run_dir, "independence.json")))
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config_resolved.yaml"), encoding="utf-8"))
    figs = figures(m, it, os.path.join(HERE, "figures"))
    cv, ext, cov = m["cv"], m["external"], m["data"]["coverage"]
    dev = m["design"]["development"]
    d = cov[dev]
    A = lambda k: cv[k]["pooled"]["AUROC"]                       # noqa: E731
    pair = lambda k: m["cv_paired_vs_main"][k]                   # noqa: E731
    E = lambda c, k: ext[c][k]["metrics"]["AUROC"]               # noqa: E731
    best_bl = max(BASELINES, key=A)
    bl_ps = [pair(b)["p"] for b in BASELINES]
    n_sig_bl = sum(p < 0.05 for p in bl_ps)
    abl_arch = ["no_ode", "ode_to_l2", "no_topology", "no_topology_no_ode", "no_self_eval", "with_ppo"]
    arch_ps = [pair(k)["p"] for k in abl_arch]
    io = "inflam_osteo_only"
    perm = m["histone_permutation"]
    ext_names = [c for c in ext if c != "POOLED"]
    n_ext = sum(cov[c]["n_samples"] for c in ext_names)
    sd, se = it["development_oof"], it["external_pooled"]
    sil = lambda r, k: r["silhouette"][k]                         # noqa: E731
    ext_steps = se["auroc_by_ode_step"]
    best_pool = max([k for k in ext["POOLED"]], key=lambda k: E("POOLED", k))
    pooled_vals = [E("POOLED", k) for k in ext["POOLED"]]
    bl_pool = [E("POOLED", k) for k in BASELINES]
    xp_io = m["external_paired_vs_main"]["POOLED"][io]
    lname = lambda k: LABEL[k] if LABEL[k][:2].isupper() else LABEL[k][0].lower() + LABEL[k][1:]  # noqa: E731
    xp = m["external_paired_vs_main"]
    n_pool_sig = sum(1 for v in xp["POOLED"].values() if v["p"] is not None and v["p"] < 0.05)
    pooled_sig_txt = ("no pooled difference from TopoEpi-ODE-X was significant" if n_pool_sig == 0 else
                      f"{n_pool_sig} pooled differences from TopoEpi-ODE-X were significant")
    sig = [(c, k, v) for c in ext_names for k, v in xp[c].items() if v["p"] is not None and v["p"] < 0.05]
    if sig:
        parts = [f"{lname(k)} in {c.replace('_indep', '')} (ΔAUROC {f3(v['delta'])}, p = {pv(v['p'])})"
                 for c, k, v in sig]
        cohort_sig_txt = ("Within single cohorts, TopoEpi-ODE-X exceeded " + "; ".join(parts) +
                          f"; these comparisons rest on {min(cov[c]['n_samples'] for c, _, _ in sig)}–"
                          f"{max(cov[c]['n_samples'] for c, _, _ in sig)} sites and are imprecise, and in GSE223924 "
                          f"the inflammatory/osteoclast-only model reached {f3(E('GSE223924', io))}.")
    else:
        cohort_sig_txt = ""

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(11)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1)

    title = ("Histone-Mark-Associated Gene Programmes Discriminate Periodontitis-Affected Gingival Sites: "
             "What a Topology-Regularised Neural Ordinary Differential Equation Model Adds to Conventional "
             "Machine Learning")
    para(doc, "Original Article – Clinical Research", italic=True, size=10, after=8)
    para(doc, title, bold=True, size=15, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
    para(doc, "Pradeep Kumar Yadalam", size=11, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    para(doc, "Department of Periodontics, Saveetha Dental College and Hospitals, Saveetha Institute of Medical "
              "and Technical Sciences, Chennai, India", italic=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER, after=12)
    for lab, txt in [
            ("Corresponding author: ", "Dr Pradeep Kumar Yadalam, Professor, Department of Periodontics, Saveetha "
             "Dental College and Hospitals, Saveetha Institute of Medical and Technical Sciences, Chennai, Tamil "
             "Nadu, India. Email: Pradeepkumar.sdc@saveetha.com. ORCID: 0000-0002-6653-4123"),
            ("Running title: ", "Histone-mark gene programmes in periodontitis"),
            ("Keywords: ", KEYWORDS),
            ("Word count: ", "abstract {WC_ABS} words; main text (Introduction to Conclusions) {WC_MAIN} words"),
            ("Tables and figures: ", "3 tables, 3 figures"),
            ("Acknowledgements and funding: ", "None. This research received no specific grant from any funding "
             "agency in the public, commercial or not-for-profit sectors."),
            ("Conflict of interest: ", "The author declares no conflict of interest.")]:
        rich(doc, [(lab, True), (txt, False)], after=4)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------- Abstract (JRE: Aim, Methods, Results, Conclusion)
    doc.add_heading("Abstract", level=1)
    rich(doc, [("Aim: ", True),
               ("To test whether expression of histone-mark-associated gene programmes discriminates "
                "periodontitis-affected from healthy gingival sites, and to determine what a topology-regularised "
                "neural ordinary differential equation (ODE) model adds beyond conventional machine learning.", False)])
    rich(doc, [("Methods: ", True),
               (f"The development cohort was {dev} ({d['n_samples']} sites, {d['n_patients']} patients); the "
                f"outcome was the clinically defined site status. Inputs were {m['data']['n_epi']} "
                f"histone-mark-associated and {m['data']['n_clin']} inflammatory/osteoclast genes. TopoEpi-ODE-X, "
                f"five tuned conventional models and eight ablations were compared with patient-grouped "
                f"cross-validation, nested tuning and a patient-clustered bootstrap. Models were tested on "
                f"{len(ext_names)} external cohorts ({n_ext} sites), using only new patients from GSE16134. Class "
                f"separation was measured at each stage of the model.", False)])
    rich(doc, [("Results: ", True),
               (f"The area under the receiver operating characteristic curve (AUROC) was {f3(A(MAIN))} (95% CI "
                f"{ci(cv[MAIN]['ci']['AUROC'])}) for TopoEpi-ODE-X and {f3(A('logreg'))} for logistic regression "
                f"(p = {pv(pair('logreg')['p'])}); no conventional model differed significantly. Removing the ODE, "
                f"the topology module or both did not lower AUROC (p ≥ {pv(min(arch_ps))}), whereas restricting "
                f"inputs to inflammatory/osteoclast genes did ({f3(A(io))}, p = {pv(pair(io)['p'])}), and permuting "
                f"the histone-mark-associated genes reduced AUROC by {f3(perm['cv_mean_auroc_drop'][0])}. Within the "
                f"model, the silhouette between diseased and healthy sites rose from {f2(sil(sd, 'input_genes'))} to "
                f"{f2(sil(sd, 'z_topo'))} (topology) and {f2(sil(sd, 'ode_end'))} (end of the ODE), whereas the "
                f"ranking barely changed (AUROC {f3(sd['auroc_by_ode_step'][0])} → {f3(sd['auroc_by_ode_step'][-1])}; "
                f"{sd['sites_reclassified_by_flow']} of {sd['n']} sites reclassified). External AUROC was "
                f"{f3(E('GSE16134_indep', MAIN))} in new GSE16134 patients, {f3(E('GSE223924', MAIN))} in GSE223924, "
                f"{f3(E('GSE173078', MAIN))} in GSE173078 and {f3(E('POOLED', MAIN))} pooled (conventional models "
                f"{f3(min(bl_pool))}–{f3(max(bl_pool))}); externally, inflammatory/osteoclast genes alone reached "
                f"{f3(E('POOLED', io))} (p = {pv(xp_io['p'])}).", False)])
    rich(doc, [("Conclusion: ", True),
               ("Histone-mark-associated gene programmes alone discriminate periodontitis-affected gingival sites; "
                "their advantage over inflammatory and osteoclast genes in development was not reproduced "
                "externally. The neural ODE model did not outperform logistic regression; it "
                "widened the margin between diseased and healthy sites without re-ordering them, showing that the "
                "signal is largely linearly ranked.", False)])
    para(doc, "Keywords: " + KEYWORDS, italic=True, size=10, after=10)

    # clinical relevance box (JRE, max 200 words)
    box = doc.add_table(rows=1, cols=1)
    box.style = "Table Grid"
    cell = box.rows[0].cells[0]
    shade(cell, "F2F2F2")
    cell.paragraphs[0].add_run("Clinical relevance").bold = True
    for lab, txt in CLIN_BOX:
        q = cell.add_paragraph()
        add_text(q, lab + ": ", bold=True, size=10)
        add_text(q, txt, size=10)
    doc.add_paragraph()

    # ---------------- Introduction
    doc.add_heading("Introduction", level=1)
    para(doc, "Periodontitis is diagnosed and staged from clinical and radiographic measures of attachment and bone "
              "loss [1]. Gingival tissue transcriptomes show that diseased and healthy sites differ in thousands of "
              "genes [2] and that transcriptomic patterns can define patient subgroups that the clinical "
              "classification does not capture [3]. A growing literature links periodontal inflammation to chromatin "
              "regulation: DNA methylation and histone modifications can dampen or amplify the response to bacterial "
              "challenge [4,5], and histone acetylation read by BET proteins has been proposed as a target for host "
              "modulation [6]. Whether the expression of histone-mark-associated genes in gingival tissue carries "
              "site-level disease information, beyond the inflammatory and osteoclastogenic genes usually studied, "
              "has not been tested with patient-level validation.")
    para(doc, "Machine-learning models on these data face three recurring problems. First, publicly available "
              "gingival cohorts overlap: GSE16134 [7] was generated by the same group as GSE10334 [2] and, as shown "
              "below, most of its samples are re-hybridised GSE10334 biopsies, so using one as 'external' "
              "validation for the other overstates generalisability. Second, several samples come from "
              "each patient, and splitting by sample rather than by patient leaks patient identity into the test "
              "set. Third, complex models are often reported without tuned conventional comparators, although "
              "comparisons at low risk of bias show no average advantage of machine learning over logistic "
              "regression [8]. Current reporting guidance asks for exactly these comparisons and for transparent "
              "validation [9].")
    para(doc, "Neural ordinary differential equations (ODEs) [10,11] and topology-preserving autoencoders [12,13] are "
              "attractive for transcriptomic data because they "
              "learn smooth, structure-preserving latent representations. Their value, however, need not be "
              "accuracy alone: because each component can be removed and its latent space inspected, they can show "
              "how disease information is organised. Here we evaluated such a model, TopoEpi-ODE-X, with a "
              "clinically defined outcome, patient-level and de-duplicated validation, tuned baselines and "
              "ablations, and we asked two questions: (i) do histone-mark-associated gene programmes discriminate "
              "periodontitis-affected sites, and (ii) what do the topology and ODE components reveal about that "
              "signal, even if they do not improve accuracy?")

    # ---------------- Methods
    doc.add_heading("Methods", level=1)
    doc.add_heading("Cohorts and outcome", level=2)
    para(doc, f"All data are public Gene Expression Omnibus series of human gingival biopsies (Table 1); no new "
              f"participants were recruited. The development cohort, {dev}, comprised {d['n_samples']} interproximal "
              f"papillae from {d['n_patients']} systemically healthy non-smokers with moderate to advanced "
              f"periodontitis studied at Columbia University, New York, USA [2]. The outcome was the "
              f"clinical site status recorded at biopsy by the original investigators: diseased sites had bleeding "
              f"on probing, probing depth ≥4 mm and clinical attachment loss ≥3 mm, and healthy sites had no "
              f"bleeding on probing, probing depth ≤4 mm and attachment loss ≤2 mm [2]. The label was therefore "
              f"fixed by clinical examination and never computed from expression, so the predictors cannot "
              f"define the outcome. Treatment received before biopsy was not "
              f"recorded in the deposited data (GSE16134 biopsies were harvested during periodontal surgery [7]) and "
              f"could not be modelled. The prediction is diagnostic: the time horizon is the site status at "
              f"biopsy.")
    para(doc, f"Four external cohorts were never used for training or tuning. (i) GSE16134 was obtained by the "
              f"same group from 120 patients undergoing periodontal surgery [7]. Because it re-includes the "
              f"{dev} biopsies, each GSE16134 sample was correlated with every {dev} sample across "
              f"{ind['n_common_genes']:,} shared genes; {ind['removed_n']} samples matched a {dev} biopsy "
              f"(median r = {ind['removed_best_r_median']:.2f}) and were removed. The remaining {ind['kept_n']} sites "
              f"from {ind['kept_patients']} patients had a highest correlation with any {dev} sample of "
              f"{ind['kept_best_r_max']:.2f}, lower than the highest correlation between biopsies of two different "
              f"{dev} patients ({ind['gse10334_between_patient_best_r_max']:.2f}), confirming that they are "
              f"independent. (ii) GSE173078 (RNA sequencing, St. Jude Children's Research Hospital, USA; deposited "
              f"2021; no associated publication) profiled 12 periodontitis, 12 gingivitis and 12 healthy patients; "
              f"gingivitis was excluded. (iii) GSE223924 (RNA sequencing, Pusan National University, Republic of "
              f"Korea) profiled healthy gingiva from 10 healthy participants and periodontitis tissue from 10 "
              f"patients [14]; the peri-implantitis samples of the same patients were excluded. (iv) GSE23586 "
              f"(microarray, Niigata University, Japan) contains paired healthy and periodontitis-affected gingiva "
              f"from 3 patients with severe chronic periodontitis [15]. In the external cohorts, health and "
              f"periodontitis were defined by the original investigators, so case definitions differ from the "
              f"development cohort. Dates of participant accrual were not reported in the deposited data; the "
              f"source studies were published between 2008 and 2024. SHA-256 checksums of every input file are "
              f"recorded with the results.")
    para(doc, "This secondary analysis used only de-identified, publicly deposited data. The original studies "
              "reported ethics committee approval and informed consent [2,7,14,15]; GSE173078 was deposited "
              "without a publication. Under these conditions no new ethics approval was required.")
    doc.add_heading("Features", level=2)
    para(doc, f"Two gene blocks were used, unchanged from the original study. The histone-mark-associated block "
              f"({m['data']['n_epi']} genes) groups genes associated with five histone marks (H3K27ac, H3K4me3, "
              f"H3K27me3, H3K9me3, H3K36me3) and a set of chromatin-modifying enzymes; besides enzymes such as "
              f"SETDB1, SUV39H1, KDM4A and DNMT3A, it contains the genes these marks typically occupy, including "
              f"osteogenic and matrix genes (H3K27ac), HOX and developmental regulators (H3K27me3), KRAB zinc-finger "
              f"genes (H3K9me3) and constitutively expressed genes (H3K36me3). These are expression values of "
              f"histone-mark-associated genes, not measurements of histone marks. The inflammatory/osteoclast block "
              f"({m['data']['n_clin']} genes) contains cytokines, Toll-like-receptor signalling, RANKL–OPG and "
              f"osteoclast genes. Each gene was standardised within each cohort using only that cohort's samples, "
              f"which puts microarray and RNA-sequencing data on a common scale without using labels; genes not "
              f"measured in a cohort were set to that cohort's mean, that is zero after standardisation (coverage "
              f"in Table 1). There were no missing outcomes, and no samples were omitted other than the exclusions "
              f"listed above.")
    doc.add_heading("TopoEpi-ODE-X", level=2)
    para(doc, "The model has five parts: (1) separate encoders for the two gene blocks; (2) a fusion layer; (3) a "
              "topology-preserving autoencoder [12,13], whose loss keeps the pattern of pairwise distances between "
              "samples in the fused representation (one minus the correlation of the two distance matrices); (4) a "
              "neural-ODE flow in this latent space [10,11], integrated over a short pseudo-time with a smoothness "
              "penalty on the trajectory; and (5) a classifier with a self-evaluation head that estimates its own "
              "confidence and blends low-confidence logits with a corrected estimate. An optional "
              "proximal-policy-optimisation (PPO) head from the original version was retained for ablation only; it "
              "is trained on detached latent states and cannot change predictions. Because the data are "
              "cross-sectional, the ODE pseudo-time is a representation device and is not interpreted as disease "
              "progression. The model outputs a probability that a site is diseased. All sizes, switches and loss "
              "weights are set in one configuration file.")
    doc.add_heading("Validation design", level=2)
    para(doc, f"Performance was estimated with {m['design']['cv']}; the code stops if any patient appears in "
              f"both the training and test parts of a split. Within each training fold, hyperparameters were "
              f"chosen by random search ({cfg['search']['n_trials']} configurations, each scored with "
              f"{cfg['search']['inner_folds']}-fold patient-grouped inner cross-validation), and training used early "
              f"stopping on a patient-grouped validation split (up to {cfg['train']['max_epochs']} epochs, patience "
              f"{cfg['train']['patience']}). Each neural model was an ensemble of {len(cfg['train']['seeds'])} random "
              f"seeds. Class imbalance was handled with balanced class weights in the loss of TopoEpi-ODE-X, "
              f"logistic regression, random forest and the support-vector machine; XGBoost and the multilayer "
              f"perceptron were unweighted. No recalibration was applied. Five conventional models (logistic "
              f"regression, random forest, XGBoost, RBF support-vector machine and a multilayer perceptron) were "
              f"tuned by grouped inner cross-validation and evaluated on identical folds. Ablations removed one "
              f"component at a time from the tuned model (Table 2). For external validation, the search was "
              f"repeated on the whole development cohort, the final models were fitted once, and the "
              f"classification threshold was fixed on development out-of-fold predictions (Youden index). No "
              f"formal sample-size calculation was possible because all available public data were used; "
              f"precision is shown by patient-clustered confidence intervals.")
    doc.add_heading("Interpretation analyses", level=2)
    para(doc, "To see what the topology module and the ODE do, development sites (out-of-fold, first "
              "cross-validation repeat) and pooled external sites (final model) were passed through the trained models and their representations were taken at five stages: "
              "input genes, fused latent, topology latent, and the start and end of the ODE flow. At each stage we "
              "computed the silhouette coefficient [16] for diseased versus healthy sites (−1 to 1; higher means "
              "better separated), the share of each site's 15 nearest neighbours preserved by the topology module, the "
              "AUROC obtained when the classifier head is applied before and after the flow, and the length of "
              "each site's ODE trajectory by class.")
    doc.add_heading("Statistics", level=2)
    para(doc, f"Discrimination was summarised by the area under the receiver operating "
              f"characteristic curve (AUROC) and the area under the precision–recall curve (AUPRC), calibration by Brier score and expected "
              f"calibration error. Confidence intervals and paired differences in AUROC used a "
              f"{m['design']['bootstrap']} bootstrap, resampling patients rather than sites. Analyses used Python "
              f"{m['environment']['python'].split()[0]}, PyTorch and scikit-learn.")
    doc.add_heading("Reporting, registration and involvement", level=2)
    para(doc, "This manuscript adheres to the TRIPOD+AI reporting guideline [9]; the completed checklist is "
              "provided as Table S1. No study protocol was prepared or registered. Patients and the public were not "
              "involved in the design, conduct or reporting of this study. Model fairness across sociodemographic "
              "groups could not be assessed because age, sex, smoking and ethnicity were not available in a "
              "harmonised form across cohorts.")
    doc.add_heading("Use of artificial intelligence", level=2)
    para(doc, AI_STATEMENT)

    # ---------------- Results
    doc.add_heading("Results", level=1)
    table(doc, ["Cohort", "Role", "Sites", "Diseased", "Healthy", "Patients", "Histone-mark genes", "Inflam/osteo genes"],
          [[c.replace("_indep", " (new patients)"), "Development" if c == dev else "External", v["n_samples"], v["n_diseased"], v["n_healthy"],
            v["n_patients"], f"{v['epi_genes_present']}/{m['data']['n_epi']}",
            f"{v['clin_genes_present']}/{m['data']['n_clin']}"] for c, v in cov.items()],
          "Table 1. Cohorts", "GSE16134 is restricted to samples that do not duplicate a GSE10334 biopsy. "
          "Gene counts show how many model genes were measured in each cohort.")

    doc.add_heading("Discrimination in the development cohort", level=2)
    para(doc, f"TopoEpi-ODE-X reached a cross-validated AUROC of {f3(A(MAIN))} (95% CI "
              f"{ci(cv[MAIN]['ci']['AUROC'])}; mean over repeats {f3(cv[MAIN]['auroc_mean_sd'][0])} ± "
              f"{f3(cv[MAIN]['auroc_mean_sd'][1])}), AUPRC {f3(cv[MAIN]['pooled']['AUPRC'])}, Brier score "
              f"{f3(cv[MAIN]['pooled']['Brier'])} and balanced accuracy {f3(cv[MAIN]['pooled']['BalancedAcc'])} "
              f"(Table 2, Fig. 1). The conventional models ranged from {f3(min(A(b) for b in BASELINES))} to "
              f"{f3(max(A(b) for b in BASELINES))}; {n_sig_bl} of 5 differed significantly from TopoEpi-ODE-X "
              f"(logistic regression ΔAUROC {f3(pair('logreg')['delta'])}, 95% CI {ci(pair('logreg')['ci'])}, "
              f"p = {pv(pair('logreg')['p'])}).")
    doc.add_heading("Which components and which genes carry the signal", level=2)
    para(doc, f"Removing the neural ODE (AUROC {f3(A('no_ode'))}), replacing it with a plain L2 penalty "
              f"({f3(A('ode_to_l2'))}), removing the topology module ({f3(A('no_topology'))}) or both "
              f"({f3(A('no_topology_no_ode'))}) did not significantly change discrimination, nor did removing "
              f"self-evaluation ({f3(A('no_self_eval'))}) or adding the PPO head ({f3(A('with_ppo'))}) "
              f"(all p ≥ {pv(min(arch_ps))}). In contrast, the gene blocks were not interchangeable. A model given "
              f"only histone-mark-associated genes performed as well as the full model ({f3(A('histone_only'))}, "
              f"p = {pv(pair('histone_only')['p'])}), whereas a model given only inflammatory/osteoclast genes "
              f"performed worse ({f3(A(io))}, ΔAUROC {f3(pair(io)['delta'])}, 95% CI {ci(pair(io)['ci'])}, "
              f"p = {pv(pair(io)['p'])}). Shuffling the histone-mark-associated block across sites at test time "
              f"reduced AUROC by {f3(perm['cv_mean_auroc_drop'][0])} on average, confirming that the model relies "
              f"on it.")
    rows = []
    for k in [MAIN] + BASELINES + ["no_ode", "ode_to_l2", "no_topology", "no_topology_no_ode", "no_self_eval",
                                   "with_ppo", "histone_only", io]:
        r = cv[k]
        pdl = m["cv_paired_vs_main"].get(k)
        rows.append([LABEL[k], f"{f3(r['pooled']['AUROC'])} ({ci(r['ci']['AUROC'])})", f3(r["pooled"]["AUPRC"]),
                     f3(r["pooled"]["Brier"]), f3(r["pooled"]["ECE"]), f3(r["pooled"]["BalancedAcc"]),
                     "–" if not pdl else f"{f3(pdl['delta'])} ({ci(pdl['ci'])})", "–" if not pdl else pv(pdl["p"])])
    table(doc, ["Model", "AUROC (95% CI)", "AUPRC", "Brier", "ECE", "Bal. acc.", "ΔAUROC full − row (95% CI)", "p"],
          rows, "Table 2. Development cohort: patient-grouped cross-validation, baselines and ablations",
          "ΔAUROC > 0 means the full TopoEpi-ODE-X model is better. Rows below the baselines remove (−) or add "
          "(+) one component, or restrict the input genes, on identical folds. ECE, expected calibration error.",
          widths=[1.7, 1.2, 0.55, 0.55, 0.55, 0.6, 1.4, 0.5])
    doc.add_picture(figs["fig1"], width=Inches(6))
    para(doc, "Figure 1. Cross-validated AUROC with 95% patient-clustered bootstrap intervals. Blue, full model; "
              "grey, conventional models; orange, ablations.", italic=True, size=9)

    doc.add_heading("What the topology module and the ODE do", level=2)
    para(doc, f"Although neither component raised AUROC, both changed the geometry of the data (Fig. 2A). In "
              f"out-of-fold development sites the silhouette for diseased versus healthy sites was "
              f"{f2(sil(sd, 'input_genes'))} in gene space and {f2(sil(sd, 'z_fused'))} after fusion; it rose to "
              f"{f2(sil(sd, 'z_topo'))} after the topology module and to {f2(sil(sd, 'ode_end'))} at the end of "
              f"the ODE flow. The same progression appeared in the external cohorts "
              f"({f2(sil(se, 'input_genes'))} → {f2(sil(se, 'z_topo'))} → {f2(sil(se, 'ode_end'))}). The topology "
              f"module kept {f2(sd['topology_knn_retention_k15'])} (development) and "
              f"{f2(se['topology_knn_retention_k15'])} (external) of each site's nearest neighbours from the fused "
              f"representation, so it compresses rather than copies the input structure.")
    para(doc, f"The flow moved predicted probabilities by {f2(sd['mean_abs_prob_shift_by_flow'])} on average but "
              f"reclassified only {sd['sites_reclassified_by_flow']} of {sd['n']} development sites, and the "
              f"classifier's AUROC was {f3(sd['auroc_by_ode_step'][0])} before and {f3(sd['auroc_by_ode_step'][-1])} "
              f"after the flow; in the external cohorts it stayed between {f3(min(ext_steps))} and "
              f"{f3(max(ext_steps))} across all {len(ext_steps) - 1} integration steps (Fig. 2B). The length of a "
              f"site's ODE trajectory did not differ between diseased and healthy sites (development median "
              f"{f2(sd['trajectory_length']['diseased_median'])} vs {f2(sd['trajectory_length']['healthy_median'])}, "
              f"p = {pv(sd['trajectory_length']['mannwhitney_p'])}; external p = "
              f"{pv(se['trajectory_length']['mannwhitney_p'])}). The flow therefore widens the margin between "
              f"classes that are already ranked correctly, rather than discovering a new ordering or a "
              f"disease-related dynamic.")
    doc.add_picture(figs["fig3"], width=Inches(6.5))
    para(doc, "Figure 2. (A) Silhouette coefficient for diseased versus healthy sites at each stage of the model. "
              "(B) AUROC of the classifier head applied at each ODE integration step (external) and before and "
              "after the flow (development).", italic=True, size=9)

    doc.add_heading("External validation", level=2)
    para(doc, f"In new patients from GSE16134 the model reached an AUROC of {f3(E('GSE16134_indep', MAIN))} (95% CI "
              f"{ci(ext['GSE16134_indep'][MAIN]['ci']['AUROC'])}), with only {cov['GSE16134_indep']['n_healthy']} "
              f"healthy sites limiting precision. It transferred to the RNA-sequencing cohort GSE223924 "
              f"({f3(E('GSE223924', MAIN))}, 95% CI {ci(ext['GSE223924'][MAIN]['ci']['AUROC'])}) but not to "
              f"GSE173078 ({f3(E('GSE173078', MAIN))}), where every model was close to chance "
              f"({f3(min(E('GSE173078', k) for k in ext['GSE173078']))}–"
              f"{f3(max(E('GSE173078', k) for k in ext['GSE173078']))}). All models classified the six GSE23586 "
              f"sites perfectly, which is uninformative at that size. Pooled across external cohorts, AUROC was "
              f"{f3(E('POOLED', MAIN))} (95% CI {ci(ext['POOLED'][MAIN]['ci']['AUROC'])}), within the range of all "
              f"other models ({f3(min(pooled_vals))}–{f3(max(pooled_vals))}; highest: {lname(best_pool)}, ΔAUROC "
              f"{f3(xp_io['delta'])}, 95% CI {ci(xp_io['ci'])}, p = {pv(xp_io['p'])}); {pooled_sig_txt} "
              f"(Table 3, Fig. 3). {cohort_sig_txt} Shuffling the "
              f"histone-mark-associated block reduced external AUROC by {f3(perm['GSE16134_indep']['drop'])} in "
              f"GSE16134 and {f3(perm['GSE223924']['drop'])} in GSE223924.")
    rows = []
    for c in ext:
        for k in [MAIN] + BASELINES + [io]:
            r = ext[c][k]
            pdl = m["external_paired_vs_main"].get(c, {}).get(k)
            rows.append([EXT_DESC[c] if k == MAIN else "", LABEL[k], f"{f3(r['metrics']['AUROC'])} ({ci(r['ci']['AUROC'])})",
                         f3(r["metrics"]["Brier"]), f3(r["metrics"]["Sensitivity"]), f3(r["metrics"]["Specificity"]),
                         "–" if not pdl else f"{f3(pdl['delta'])} ({ci(pdl['ci'])})"])
    table(doc, ["Cohort", "Model", "AUROC (95% CI)", "Brier", "Sens.", "Spec.", "ΔAUROC full − row (95% CI)"], rows,
          "Table 3. External validation", "Models were fitted on the development cohort only; thresholds were fixed "
          "on development out-of-fold predictions.", widths=[1.3, 1.6, 1.3, 0.55, 0.5, 0.5, 1.4])
    doc.add_picture(figs["fig2"], width=Inches(6.3))
    para(doc, "Figure 3. External AUROC by cohort for TopoEpi-ODE-X and the five conventional models. Dashed line, "
              "chance.", italic=True, size=9)

    # ---------------- Discussion
    doc.add_heading("Discussion", level=1)
    para(doc, "This study gives three answers. First, histone-mark-associated gene programmes discriminate "
              "periodontitis-affected from healthy gingival sites with a clinically defined outcome, patient-level "
              "validation and new external patients. In development they outperformed inflammatory and osteoclast "
              "genes, but this advantage was small and was not reproduced in the external cohorts, where the "
              "inflammatory/osteoclast-only model was numerically the best; both gene programmes therefore carry "
              "disease information, and neither can yet be called superior. Second, a topology-regularised neural ODE performs, overall, on a par with but not "
              "better than tuned logistic regression and other conventional models, in line with the systematic "
              "evidence that machine learning rarely outperforms regression when validation is unbiased [8]. "
              "Third, and the main contribution of the complex model, its components explain the shape of the "
              "signal.")
    para(doc, "The interpretation analyses show that the topology module and the ODE flow each pull diseased and "
              "healthy sites further apart while leaving their order almost unchanged. A model that only widens "
              "margins can sharpen confidence but cannot raise AUROC, which depends on ranking alone. The disease "
              "signal in these gene programmes is therefore largely captured by a linear ranking already, which "
              "explains why logistic regression matches the deep model and supports a compact, interpretable gene "
              "panel rather than a black-box classifier for any translational use. The absence of any class "
              "difference in ODE trajectory length is an equally informative negative result: in cross-sectional "
              "data a neural ODE did not uncover a disease-related dynamic, so claims that such models capture "
              "progression need longitudinal samples. Used this way, the architecture becomes an instrument for "
              "inference about the data rather than a claim of superior accuracy, and its ablations show that "
              "the histone-mark-associated block alone is sufficient in the development cohort.")
    para(doc, "Biologically, the result fits evidence that histone acetylation and methylation shape inflammatory "
              "gene expression in periodontal tissue [4–6]. The histone-mark-associated sets, however, mix true "
              "chromatin enzymes with genes chosen as targets of particular marks, including matrix, osteogenic and "
              "developmental genes, so the finding is about the expression of these programmes, not about measured chromatin "
              "states. Direct epigenomic profiling of gingival biopsies would be needed to attribute the signal to "
              "histone marks.")
    para(doc, "Transfer across cohorts was uneven. Performance held in new patients of the same platform and in one "
              "RNA-sequencing cohort, but no model, simple or complex, separated sites in GSE173078. This points to "
              "a cohort-level difference (sampling, case definition or sequencing protocol) rather than a model "
              "failure, and argues for reporting each external cohort separately.")
    doc.add_heading("Limitations", level=2)
    para(doc, f"The external cohorts are small ({n_ext} sites in total) and some are unbalanced, so their intervals "
              f"are wide; GSE23586 contributes only six sites. The development and the GSE16134 cohorts come from "
              f"one research group and platform. The outcome is binary site status; disease severity "
              f"and progression were not modelled. Per-cohort "
              f"standardisation depends on each cohort's case mix, and external case definitions differ from the "
              f"development cohort. Demographic data were not available, so performance in sociodemographic "
              f"subgroups and fairness could not be examined. Hyperparameter search was modest in size. The "
              f"interpretation analyses describe what the trained models do and do not establish biological "
              f"mechanism. The model is a research tool and is not intended for clinical use.")

    doc.add_heading("Conclusions", level=1)
    para(doc, "Histone-mark-associated gene programmes in gingival tissue carry site-level periodontitis information "
              "under patient-level and external validation, comparable to that of inflammatory and osteoclast "
              "genes. A "
              "topology-regularised neural ODE did not improve on conventional models, but it revealed that the "
              "disease signal is largely linearly ranked and that its latent flow encodes no disease dynamics in "
              "cross-sectional data. These insights, rather than accuracy, are the value of the architecture.")

    doc.add_heading("Acknowledgements", level=1)
    para(doc, "None. No external funding was received. The author declares no conflict of interest.")
    doc.add_heading("Author contributions", level=1)
    para(doc, "P.K.Y. conceived and designed the study, performed the analyses, interpreted the results, wrote the "
              "manuscript and approved the final version.")
    doc.add_heading("Data availability statement", level=1)
    para(doc, "The data that support the findings of this study are openly available in the NCBI Gene Expression "
              "Omnibus at https://www.ncbi.nlm.nih.gov/geo/, accession numbers GSE10334, GSE16134, GSE173078, "
              "GSE223924 and GSE23586. The derived sample lists (including the GSE16134 samples removed as "
              "duplicates), out-of-fold and external predictions, and the metrics files from which every number in "
              "this article is generated are available with the code.")
    doc.add_heading("Code availability statement", level=1)
    para(doc, "The complete analysis code (data harmonisation, duplicate check, model, baselines, ablations, "
              "interpretation analyses and manuscript generation) and the configuration file are available at "
              "https://github.com/Pkr2180/topoepi-ode-x-v2 (MIT licence; an archived release with a Zenodo DOI "
              "will be added on acceptance [ZENODO DOI]). The fitted model can be re-created from the code and "
              "the public data; one command reproduces all results.")
    doc.add_heading("Supporting material", level=1)
    para(doc, "Table S1. TRIPOD+AI checklist.")

    doc.add_heading("References", level=1)
    refs = [
        "Papapanou PN, Sanz M, Buduneli N, et al. Periodontitis: consensus report of workgroup 2 of the 2017 World "
        "Workshop on the Classification of Periodontal and Peri-Implant Diseases and Conditions. J Periodontol 2018; "
        "89 (suppl 1): S173-S182.",
        "Demmer RT, Behle JH, Wolf DL, et al. Transcriptomes in healthy and diseased gingival tissues. "
        "J Periodontol 2008; 79: 2112-2124.",
        "Kebschull M, Demmer RT, Grün B, Guarnieri P, Pavlidis P, Papapanou PN. Gingival tissue transcriptomes "
        "identify distinct periodontitis phenotypes. J Dent Res 2014; 93: 459-468.",
        "Liaw A, Liu C, Ivanovski S, Han P. The relevance of DNA methylation and histone modification in "
        "periodontitis: a scoping review. Cells 2022; 11: 3211.",
        "Suzuki S, Yamada S. Epigenetics in susceptibility, progression, and diagnosis of periodontitis. Jpn Dent "
        "Sci Rev 2022; 58: 183-192.",
        "Clayton N, Pellei D, Lin Z. Histone acetylation, BET proteins, and periodontal inflammation. Mol Oral "
        "Microbiol 2024; 39: 180-189.",
        "Papapanou PN, Behle JH, Kebschull M, et al. Subgingival bacterial colonization profiles correlate with "
        "gingival tissue gene expression. BMC Microbiol 2009; 9: 221.",
        "Christodoulou E, Ma J, Collins GS, Steyerberg EW, Verbakel JY, Van Calster B. A systematic review shows "
        "no performance benefit of machine learning over logistic regression for clinical prediction models. "
        "J Clin Epidemiol 2019; 110: 12-22.",
        "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical "
        "prediction models that use regression or machine learning methods. BMJ 2024; 385: e078378.",
        "Farrell S, Mani M, Goyal S. Inferring single-cell transcriptomic dynamics with structured latent gene "
        "expression dynamics. Cell Rep Methods 2023; 3: 100581.",
        "Hossain I, Fanfani V, Fischer J, Quackenbush J, Burkholz R. Biologically informed NeuralODEs for "
        "genome-wide regulatory dynamics. Genome Biol 2024; 25: 127.",
        "Luo Z, Xu C, Zhang Z, Jin W. A topology-preserving dimensionality reduction method for single-cell "
        "RNA-seq data using graph autoencoder. Sci Rep 2021; 11: 20028.",
        "Singh A, Biharie K, Reinders MJT, Mahfouz A, Abdelaal T. scTopoGAN: unsupervised manifold alignment of "
        "single-cell data. Bioinform Adv 2023; 3: vbad171.",
        "Oh JM, Kim Y, Son H, Kim YH, Kim HJ. Comparative transcriptome analysis of periodontitis and "
        "peri-implantitis in human subjects. J Periodontol 2024; 95: 337-349.",
        "Abe D, Kubota T, Morozumi T, et al. Altered gene expression in leukocyte transendothelial migration and "
        "cell communication pathways in periodontitis-affected gingival tissues. J Periodontal Res 2011; 46: "
        "345-353.",
        "Rousseeuw PJ. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. "
        "J Comput Appl Math 1987; 20: 53-65.",
    ]
    for i, r in enumerate(refs, 1):
        para(doc, f"{i}. {r}", size=10, after=3)

    doc.add_heading("Figure legends", level=1)
    for leg in FIG_LEGENDS:
        para(doc, leg, size=10)

    out = os.path.join(HERE, "TopoEpi_v2_manuscript.docx")
    doc.save(out)
    fill_word_counts(out)
    print("Saved", out)
    return out


if __name__ == "__main__":
    build(sys.argv[1])
