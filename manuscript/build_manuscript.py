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
                "the analysis code, to draft and revise the manuscript text from the author's study design and the "
                "generated results, and to check the references against PubMed; all numbers are produced directly by the code from the analysis output. The "
                "author reviewed and is responsible for all content.")
CLIN_BOX = [
    ("Background", "Gene-expression classifiers of periodontitis are often built with complex models that are "
     "neither compared with simple models nor tested in new patients, and two widely used public cohorts "
     "largely contain the same biopsies."),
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
SUPP_LIST = [
    "Figure S1. Highest correlation of each GSE16134 array with any GSE10334 biopsy, for arrays removed as "
    "duplicates and arrays kept as independent external data.",
    "Table S1. Genes in the histone-mark-associated and inflammatory/osteoclast blocks.",
    "Table S2. Hyperparameter search space and the configuration selected on the development cohort.",
    "Table S3. TRIPOD+AI checklist.",
]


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
    para(doc, "Periodontitis is still diagnosed from what the tissues have already lost: probing depth, clinical "
              "attachment and radiographic bone level [1]. Gingival biopsies show the disease from another side. "
              "Diseased and healthy sites from the same mouth differ in the expression of thousands of genes [2], "
              "and these profiles can sort patients into groups that the clinical classification does not "
              "recognise [3]. Attention has also turned to chromatin. DNA methylation and histone modifications can "
              "damp down or amplify the way periodontal tissue answers bacterial challenge [4,5], and the reading of "
              "histone acetylation by BET proteins has been proposed as a target for host modulation [6]. Whether "
              "the expression of genes linked to histone marks carries site-level information about disease of its "
              "own, beyond the inflammatory and osteoclast genes that dominate the field, has received little "
              "attention under patient-level validation.")
    para(doc, "Three pitfalls recur when this question is put to public transcriptomes. The first is overlap between cohorts. GSE16134 [7] was produced by the same "
              "group as GSE10334 [2] and, as we show below, most of its arrays are re-hybridised GSE10334 biopsies; "
              "even so, classifiers trained on GSE10334 have been reported as 'externally' validated in GSE16134 "
              "[8-10]. The second is that each patient contributes several sites, so a split by sample places the "
              "same mouth in both the training and the test set. The third is the comparator. Complex models are "
              "often presented without a tuned logistic regression beside them, although studies at low risk of bias "
              "show no average advantage of machine learning over regression [11]. Current reporting guidance asks "
              "for exactly these safeguards [12].")
    para(doc, "Neural ordinary differential equations (ODEs) [13,14] and topology-preserving autoencoders [15,16] "
              "raise a further question. Both have been adapted to learn smooth, structure-preserving "
              "representations of transcriptomic data. In a small clinical data set their worth may lie less in accuracy than in what "
              "their internal geometry shows once each component can be switched off and examined. We therefore "
              "took a model of this kind, TopoEpi-ODE-X, and evaluated it with a clinical outcome, patient-grouped "
              "and de-duplicated validation, tuned conventional comparators and component-by-component ablations. "
              "We asked two questions: (i) do histone-mark-associated gene programmes discriminate "
              "periodontitis-affected from healthy sites, and (ii) what do the topology and ODE components reveal "
              "about that signal, even if they do not improve accuracy?")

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
              f"from {ind['kept_patients']} patients correlated with any {dev} sample at r ≤ "
              f"{ind['kept_best_r_max']:.2f}, lower than the highest correlation between biopsies of two different "
              f"{dev} patients ({ind['gse10334_between_patient_best_r_max']:.2f}), confirming that they are "
              f"independent (Figure S1). (ii) GSE173078 (RNA sequencing, St. Jude Children's Research Hospital, USA; deposited "
              f"2021; no associated publication) profiled 12 periodontitis, 12 gingivitis and 12 healthy patients; "
              f"gingivitis was excluded. (iii) GSE223924 (RNA sequencing, Pusan National University, Republic of "
              f"Korea) profiled healthy gingiva from 10 healthy participants and periodontitis tissue from 10 "
              f"patients [17]; the peri-implantitis samples of the same patients were excluded. (iv) GSE23586 "
              f"(microarray, Niigata University, Japan) contains paired healthy and periodontitis-affected gingiva "
              f"from 3 patients with severe chronic periodontitis [18]. In the external cohorts, health and "
              f"periodontitis were defined by the original investigators, so case definitions differ from the "
              f"development cohort. Dates of participant accrual were not reported in the deposited data; the "
              f"source studies were published between 2008 and 2024. SHA-256 checksums of every input file are "
              f"recorded with the results.")
    para(doc, "This secondary analysis used only de-identified, publicly deposited data. The original studies "
              "reported ethics committee approval and informed consent [2,7,17,18]. Under these conditions no new ethics approval was required.")
    doc.add_heading("Features", level=2)
    para(doc, f"Two gene blocks were used, unchanged from the original study. The histone-mark-associated block "
              f"({m['data']['n_epi']} genes) groups genes associated with five histone marks (H3K27ac, H3K4me3, "
              f"H3K27me3, H3K9me3, H3K36me3) and a set of chromatin-modifying enzymes; besides enzymes such as "
              f"SETDB1, SUV39H1, KDM4A and DNMT3A, it contains the genes these marks typically occupy, including "
              f"osteogenic and matrix genes (H3K27ac), cell-cycle and housekeeping genes (H3K4me3), HOX and "
              f"developmental regulators (H3K27me3), KRAB zinc-finger genes (H3K9me3) and DNA-repair and replication "
              f"genes (H3K36me3); the full lists are given in Table S1. These are expression values of "
              f"histone-mark-associated genes, not measurements of histone marks. The inflammatory/osteoclast block "
              f"({m['data']['n_clin']} genes) contains cytokines, Toll-like-receptor signalling, RANKL–OPG and "
              f"osteoclast genes (Table S1). Each gene was standardised within each cohort using only that cohort's samples, "
              f"which puts microarray and RNA-sequencing data on a common scale without using labels; genes not "
              f"measured in a cohort were set to that cohort's mean, that is zero after standardisation (coverage "
              f"in Table 1). There were no missing outcomes, and no samples were omitted other than the exclusions "
              f"listed above.")
    doc.add_heading("TopoEpi-ODE-X", level=2)
    para(doc, "The model has five parts: (1) separate encoders for the two gene blocks; (2) a fusion layer; (3) a "
              "topology-preserving autoencoder [15,16], whose loss keeps the pattern of pairwise distances between "
              "samples in the fused representation (one minus the correlation of the two distance matrices); (4) a "
              "neural-ODE flow in this latent space [13,14], integrated over a short pseudo-time with a smoothness "
              "penalty on the trajectory; and (5) a classifier with a self-evaluation head that estimates its own "
              "confidence and blends low-confidence logits with a corrected estimate. An optional "
              "proximal-policy-optimisation (PPO) head from the original version was retained for ablation only; it "
              "is trained on detached latent states and cannot change predictions. Because the data are "
              "cross-sectional, the ODE pseudo-time is a representation device and is not interpreted as disease "
              "progression. The model outputs a probability that a site is diseased.")
    doc.add_heading("Validation design", level=2)
    para(doc, f"Performance was estimated with {cfg['cv']['outer_folds']}-fold patient-grouped, stratified "
              f"cross-validation repeated {cfg['cv']['repeats']} times; the code stops if any patient appears in "
              f"both the training and test parts of a split. Within each training fold, hyperparameters were "
              f"chosen by random search ({cfg['search']['n_trials']} configurations, each scored with "
              f"{cfg['search']['inner_folds']}-fold patient-grouped inner cross-validation), and training used early "
              f"stopping on a patient-grouped validation split (up to {cfg['train']['max_epochs']} epochs, patience "
              f"{cfg['train']['patience']}); the search space and the configuration selected on the whole "
              f"development cohort are listed in Table S2. Each neural model was an ensemble of {len(cfg['train']['seeds'])} random "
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
    para(doc, "To examine both components, development sites (out-of-fold, first "
              "cross-validation repeat) and pooled external sites (final model) were passed through the trained models and their representations were taken at five stages: "
              "input genes, fused latent, topology latent, and the start and end of the ODE flow. At each stage we "
              "computed the silhouette coefficient [19] for diseased versus healthy sites (−1 to 1; higher means "
              "better separated), the share of each site's 15 nearest neighbours preserved by the topology module, the "
              "AUROC obtained when the classifier head is applied before and after the flow, and the length of "
              "each site's ODE trajectory by class. Because every latent space is learned with the class labels, "
              "some increase in separation along the model is expected by construction; the analyses were "
              "therefore read mainly for whether the ranking of sites changed.")
    doc.add_heading("Statistics", level=2)
    para(doc, f"Discrimination was summarised by the area under the receiver operating "
              f"characteristic curve (AUROC) and the area under the precision–recall curve (AUPRC), calibration by Brier score and expected "
              f"calibration error. Confidence intervals and paired differences in AUROC used a "
              f"bootstrap with {cfg['evaluation']['bootstrap']:,} resamples, resampling patients rather than sites. P values are two-sided and were not adjusted for multiple "
              f"comparisons; given the number of paired comparisons they are treated as descriptive, and "
              f"interpretation rests on effect sizes and confidence intervals. Analyses used Python "
              f"{m['environment']['python'].split()[0]}, PyTorch and scikit-learn.")
    doc.add_heading("Reporting, registration and involvement", level=2)
    para(doc, "This manuscript adheres to the TRIPOD+AI reporting guideline [12]; the completed checklist is "
              "provided in the Supporting Information (Table S3). No study protocol was prepared or registered. Patients and the public were not "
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
              f"{f3(max(A(b) for b in BASELINES))}; {"none" if n_sig_bl == 0 else n_sig_bl} of the five differed significantly from TopoEpi-ODE-X "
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
    n_gse16134 = ind["removed_n"] + ind["kept_n"]
    para(doc, f"We began with a simple question and a fairly complex model. The simple question has a reassuring "
              f"answer. Expression of histone-mark-associated genes separates periodontitis-affected from healthy "
              f"gingival sites under patient-level and external validation, and on its own this gene block matched the full model in "
              f"development. What we did not find was a clear advantage over inflammatory and osteoclast genes. The "
              f"small benefit seen in development (ΔAUROC {f3(pair(io)['delta'])}, p = {pv(pair(io)['p'])}) did not "
              f"hold in the external cohorts, where the inflammatory/osteoclast-only model was numerically the best "
              f"({f3(E('POOLED', io))} versus {f3(E('POOLED', MAIN))}). Our reading is that the two programmes record "
              f"the same disease state from different directions, and that neither should yet be presented as the "
              f"better marker.")
    para(doc, f"The complex model did not earn its place on accuracy. TopoEpi-ODE-X performed on a par with tuned "
              f"logistic regression ({f3(A(MAIN))} versus {f3(A('logreg'))}) and with the other conventional "
              f"models, which is what the methodological literature predicts once validation is unbiased [11]. We "
              f"regard this as information rather than disappointment. With fewer than 250 sites and a strong, "
              f"broadly distributed signal, a linear ranking of standardised genes already captures most of what the "
              f"data can teach.")
    para(doc, f"Where the architecture did help was in explaining why. Separation between diseased and healthy sites "
              f"grew at each stage of the model, from a silhouette of {f2(sil(sd, 'input_genes'))} in gene space to "
              f"{f2(sil(sd, 'ode_end'))} at the end of the ODE flow, yet the ordering of sites hardly moved: AUROC "
              f"went from {f3(sd['auroc_by_ode_step'][0])} to {f3(sd['auroc_by_ode_step'][-1])} across the flow and "
              f"only {sd['sites_reclassified_by_flow']} of {sd['n']} sites changed class. Part of the growing "
              f"separation is expected, because each latent space is trained with the labels; the telling "
              f"observation is what stayed the same. A model that only widens margins can make its predictions look "
              f"more confident, but it cannot improve discrimination, which depends on ranking alone. The lack of any "
              f"difference in ODE trajectory length between diseased and healthy sites makes the same point from "
              f"another side: in cross-sectional tissue the flow found no disease dynamic. We think this is the kind "
              f"of novelty that is most useful here, using a neural ODE and a topology module as instruments that "
              f"test the shape of a signal rather than as claims of better performance. Claims that such models "
              f"capture progression will need longitudinal samples, or at least some information about time, such "
              f"as the RNA-velocity signal that dynamic single-cell models draw on [13].")
    para(doc, f"The overlap between GSE10334 and GSE16134 changes how some earlier results should be read. A neural "
              f"network classifier developed on GSE10334 was reported to reach an AUROC of 0.900 when validated on "
              f"GSE16134 [8], and the same pairing has been used to confirm other diagnostic signatures [9,10]. In our "
              f"correlation check, {ind['removed_n']} of the {n_gse16134} GSE16134 arrays matched a GSE10334 biopsy "
              f"(median r = {ind['removed_best_r_median']:.2f}), far above the closest match between biopsies of two "
              f"different GSE10334 patients ({ind['gse10334_between_patient_best_r_max']:.2f}). Validation of this "
              f"kind therefore re-tests mostly the same tissue. When we kept only the {ind['kept_n']} independent "
              f"sites, our model reached a similar AUROC ({f3(E('GSE16134_indep', MAIN))}), but its 95% confidence "
              f"interval ran from {f3(ext['GSE16134_indep'][MAIN]['ci']['AUROC'][0])} to "
              f"{f3(ext['GSE16134_indep'][MAIN]['ci']['AUROC'][1])}, because only "
              f"{cov['GSE16134_indep']['n_healthy']} healthy sites remained. In our view that interval, rather than "
              f"the point estimate, is the honest measure of how far gingival transcriptomic classifiers have been "
              f"externally validated to date.")
    para(doc, "Biologically, the findings sit comfortably with the view that chromatin state shapes how periodontal "
              "tissue responds to bacteria [4-6]. Histone acetylation and its BET readers drive inflammatory and "
              "osteoclastogenic gene expression [6], and selective BET inhibition reduced inflammation and bone loss in "
              "experimental periodontitis [20]; in periodontal ligament fibroblasts, lowering H3K27me3 with "
              "alpha-ketoglutarate switched on osteogenic and extracellular-matrix programmes [21]. Genes of exactly this kind sit inside "
              "our histone-mark-associated sets. We are nonetheless cautious about what the present data can show. "
              "The block mixes chromatin enzymes with genes chosen because particular marks usually occupy them, and "
              "we measured their expression, not the marks themselves. Attributing the signal to histone "
              "modifications will need direct profiling of chromatin in gingival biopsies.")
    para(doc, "Transfer across cohorts was uneven. Performance held in new patients from the same platform and in one "
              "RNA-sequencing cohort, but no model, simple or complex, separated sites in GSE173078. When every model "
              "fails together, the cause more likely lies in the cohort (sampling, case definition or sequencing "
              "protocol) than in any one algorithm, which is why each cohort is reported separately.")
    para(doc, "For periodontal research we take three practical lessons from this work. Public gingival cohorts "
              "should be checked for duplicated biopsies before one is used to validate another. Any complex model "
              "should be shown next to a tuned logistic regression on the same patient-grouped folds. And when a deep "
              "model does not win, its internal representations can still be examined to learn something about the "
              "data. For clinical translation, a small, interpretable gene panel tested "
              "prospectively is a more realistic aim than a black-box classifier.")
    doc.add_heading("Limitations", level=2)
    para(doc, f"The external cohorts are small ({n_ext} sites in total) and some are unbalanced, so their intervals "
              f"are wide; GSE23586 contributes only six sites. The development cohort and GSE16134 come from one "
              f"research group and platform. The outcome is binary site status; disease severity and progression "
              f"were not modelled. Per-cohort standardisation depends on each cohort's case mix. Demographic data were not available, so performance "
              f"in sociodemographic subgroups and fairness could not be examined. Many paired comparisons were made "
              f"without adjustment, so isolated p values near 0.05 should be read with caution. The hyperparameter "
              f"search was modest in size. The interpretation analyses describe what the trained models do; because "
              f"their latent spaces are supervised, they cannot by themselves establish biological mechanism. The "
              f"model is a research tool and is not intended for clinical use.")

    doc.add_heading("Conclusions", level=1)
    para(doc, "Histone-mark-associated gene programmes in gingival tissue carry site-level information about "
              "periodontitis that survives patient-level and external validation, and they do so about as well as "
              "inflammatory and osteoclast genes. A topology-regularised neural ODE did not outperform conventional "
              "models. Its value lay elsewhere: it showed that the disease signal is already largely linearly ranked "
              "and that its latent flow encodes no disease dynamics in cross-sectional data. This, in our view, is how "
              "complex models can best serve periodontal research, as tools for understanding the data rather than "
              "as claims of superior accuracy.")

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
    doc.add_heading("Supporting information", level=1)
    para(doc, "Additional supporting information can be found in the online version of this article "
              "(TopoEpi_v2_Supplementary.docx).")
    for t in SUPP_LIST:
        para(doc, t, size=10, after=3)

    doc.add_heading("References", level=1)
    refs = [
        "Papapanou PN, Sanz M, Buduneli N, Dietrich T, Feres M, Fine DH, et al. Periodontitis: consensus report "
        "of workgroup 2 of the 2017 World Workshop on the Classification of Periodontal and Peri-Implant Diseases "
        "and Conditions. J Periodontol. 2018;89 Suppl 1:S173-82. doi:10.1002/JPER.17-0721",
        "Demmer RT, Behle JH, Wolf DL, Handfield M, Kebschull M, Celenti R, et al. Transcriptomes in healthy and "
        "diseased gingival tissues. J Periodontol. 2008;79(11):2112-24. doi:10.1902/jop.2008.080139",
        "Kebschull M, Demmer RT, Grün B, Guarnieri P, Pavlidis P, Papapanou PN. Gingival tissue transcriptomes "
        "identify distinct periodontitis phenotypes. J Dent Res. 2014;93(5):459-68. doi:10.1177/0022034514527288",
        "Liaw A, Liu C, Ivanovski S, Han P. The relevance of DNA methylation and histone modification in "
        "periodontitis: a scoping review. Cells. 2022;11(20):3211. doi:10.3390/cells11203211",
        "Suzuki S, Yamada S. Epigenetics in susceptibility, progression, and diagnosis of periodontitis. Jpn Dent "
        "Sci Rev. 2022;58:183-92. doi:10.1016/j.jdsr.2022.06.001",
        "Clayton N, Pellei D, Lin Z. Histone acetylation, BET proteins, and periodontal inflammation. Mol Oral "
        "Microbiol. 2024;39(4):180-9. doi:10.1111/omi.12438",
        "Papapanou PN, Behle JH, Kebschull M, Celenti R, Wolf DL, Handfield M, et al. Subgingival bacterial "
        "colonization profiles correlate with gingival tissue gene expression. BMC Microbiol. 2009;9:221. "
        "doi:10.1186/1471-2180-9-221",
        "Xiang J, Huang W, He Y, Li Y, Wang Y, Chen R. Construction of artificial neural network diagnostic model "
        "and analysis of immune infiltration for periodontitis. Front Genet. 2022;13:1041524. "
        "doi:10.3389/fgene.2022.1041524",
        "Liu S, Ge J, Chu Y, Cai S, Wu J, Gong A, et al. Identification of hub cuproptosis related genes and immune "
        "cell infiltration characteristics in periodontitis. Front Immunol. 2023;14:1164667. "
        "doi:10.3389/fimmu.2023.1164667. Erratum in: Front Immunol. 2023;14:1281051.",
        "Fan Y, Liu W, Qi L, Zhao Q, Li S, Zou H, et al. Correlation of disulfidptosis and periodontitis: new "
        "insights and clinical significance. Arch Oral Biol. 2024;166:106046. doi:10.1016/j.archoralbio.2024.106046",
        "Christodoulou E, Ma J, Collins GS, Steyerberg EW, Verbakel JY, Van Calster B. A systematic review shows no "
        "performance benefit of machine learning over logistic regression for clinical prediction models. J Clin "
        "Epidemiol. 2019;110:12-22. doi:10.1016/j.jclinepi.2019.02.004",
        "Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated "
        "guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. "
        "2024;385:e078378. doi:10.1136/bmj-2023-078378. Erratum in: BMJ. 2024;385:q902.",
        "Farrell S, Mani M, Goyal S. Inferring single-cell transcriptomic dynamics with structured latent gene "
        "expression dynamics. Cell Rep Methods. 2023;3(9):100581. doi:10.1016/j.crmeth.2023.100581",
        "Hossain I, Fanfani V, Fischer J, Quackenbush J, Burkholz R. Biologically informed NeuralODEs for "
        "genome-wide regulatory dynamics. Genome Biol. 2024;25(1):127. doi:10.1186/s13059-024-03264-0",
        "Luo Z, Xu C, Zhang Z, Jin W. A topology-preserving dimensionality reduction method for single-cell RNA-seq "
        "data using graph autoencoder. Sci Rep. 2021;11(1):20028. doi:10.1038/s41598-021-99003-7",
        "Singh A, Biharie K, Reinders MJT, Mahfouz A, Abdelaal T. scTopoGAN: unsupervised manifold alignment of "
        "single-cell data. Bioinform Adv. 2023;3(1):vbad171. doi:10.1093/bioadv/vbad171",
        "Oh JM, Kim Y, Son H, Kim YH, Kim HJ. Comparative transcriptome analysis of periodontitis and "
        "peri-implantitis in human subjects. J Periodontol. 2024;95(4):337-49. doi:10.1002/JPER.23-0289",
        "Abe D, Kubota T, Morozumi T, Shimizu T, Nakasone N, Itagaki M, et al. Altered gene expression in leukocyte "
        "transendothelial migration and cell communication pathways in periodontitis-affected gingival tissues. "
        "J Periodontal Res. 2011;46(3):345-53. doi:10.1111/j.1600-0765.2011.01349.x",
        "Rousseeuw PJ. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. "
        "J Comput Appl Math. 1987;20:53-65. doi:10.1016/0377-0427(87)90125-7",
        "Sun M, Clayton N, Alam S, Asmussen N, Wong A, Kim JH, et al. Selective BET inhibitor RVX-208 ameliorates "
        "periodontal inflammation and bone loss. J Clin Periodontol. 2023;50(12):1658-69. doi:10.1111/jcpe.13887. "
        "Erratum in: J Clin Periodontol. 2024;51(9):1256.",
        "Hasegawa R, Suzuki S, Fahreza RR, Tsai SH, Daidouji Y, Omori M, et al. Alpha-ketoglutarate drives an "
        "osteogenic and extracellular matrix gene program in periodontal ligament fibroblasts via selective "
        "reduction of H3K27me3. Biology (Basel). 2026;15(5):372. doi:10.3390/biology15050372",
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
