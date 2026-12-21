"""Supporting information for the TopoEpi-ODE-X v2 manuscript, generated from the run directory.

  py -3.12 build_supplement.py <run_dir>   ->  manuscript/TopoEpi_v2_Supplementary.docx

Figure S1  GSE16134 duplicate check (from GSE16134_duplicate_check.csv and independence.json)
Table S1   gene lists by block and set (from topoepi_v2.data.GENE_SETS and metrics.json)
Table S2   hyperparameter search space and selected configuration (config_resolved.yaml, metrics.json)
Table S3   TRIPOD+AI checklist (build_tripod.ITEMS)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_ORIENT  # noqa: E402
from docx.enum.text import WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from topoepi_v2.data import GENE_SETS  # noqa: E402
from build_tripod import ITEMS  # noqa: E402

SET_DESC = {"H3K27ac": "Osteogenic, transcription-factor and extracellular-matrix genes",
            "H3K4me3": "Cell-cycle and housekeeping genes",
            "H3K27me3": "HOX and developmental regulators",
            "H3K9me3": "KRAB zinc-finger genes and H3K9 methylation machinery",
            "H3K36me3": "H3K36 methyltransferases/demethylases, DNMT3A/B, DNA-repair and replication genes",
            "CHROM": "Chromatin-modifying enzymes and remodellers",
            "INFLAM": "Cytokines, chemokines and innate-immune signalling",
            "OSTEO": "RANKL-OPG axis and osteoclast genes"}


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def table(doc, header, rows, widths, size=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
        shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            cells[i].paragraphs[0].add_run(str(v)).font.size = Pt(size)
    for i, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths[i] * 1440)))
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
    return t


def heading(doc, text, note=None):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = True; r.font.size = Pt(12)
    if note:
        q = doc.add_paragraph()
        q.add_run(note).italic = True


def landscape(sec):
    sec.orientation = WD_ORIENT.LANDSCAPE
    if sec.page_width < sec.page_height:
        sec.page_width, sec.page_height = sec.page_height, sec.page_width


def fig_s1(run_dir, ind, out):
    d = pd.read_csv(os.path.join(run_dir, "GSE16134_duplicate_check.csv"))
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=150)
    bins = [x / 100 for x in range(30, 101, 2)]
    ax.hist(d.loc[d.status == "removed_duplicate", "best_r"], bins=bins, color="#999999",
            label=f"Removed as duplicates (n = {ind['removed_n']})")
    ax.hist(d.loc[d.status == "kept", "best_r"], bins=bins, color="#1f4e79",
            label=f"Kept, independent (n = {ind['kept_n']})")
    ax.axvline(ind["gse10334_between_patient_best_r_max"], color="#c55a11", ls="--",
               label=f"Highest r between two GSE10334 patients ({ind['gse10334_between_patient_best_r_max']:.2f})")
    ax.set_xlabel("Highest Pearson r with any GSE10334 biopsy")
    ax.set_ylabel("GSE16134 arrays")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out + ".png")
    fig.savefig(out + ".tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return out + ".png"


def main(run_dir):
    m = json.load(open(os.path.join(run_dir, "metrics.json")))
    ind = json.load(open(os.path.join(run_dir, "independence.json")))
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config_resolved.yaml"), encoding="utf-8"))
    used_epi, used_clin = m["data"]["epi_genes"], m["data"]["clin_genes"]
    figdir = os.path.join(HERE, "figures"); os.makedirs(figdir, exist_ok=True)

    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(doc.sections[0], side, Inches(0.8))
    p = doc.add_paragraph()
    r = p.add_run("Supporting Information"); r.bold = True; r.font.size = Pt(14)
    doc.add_paragraph("Histone-Mark-Associated Gene Programmes Discriminate Periodontitis-Affected Gingival Sites: "
                      "What a Topology-Regularised Neural Ordinary Differential Equation Model Adds to Conventional "
                      "Machine Learning").runs[0].italic = True
    doc.add_paragraph("Contents: Figure S1; Table S1; Table S2; Table S3.")

    # Figure S1
    heading(doc, "Figure S1. Highest correlation of each GSE16134 array with any GSE10334 biopsy")
    doc.add_picture(fig_s1(run_dir, ind, os.path.join(figdir, "FigS1_GSE16134_duplicate_check")), width=Inches(6.2))
    doc.add_paragraph(
        f"Each GSE16134 array was correlated with every GSE10334 array across {ind['n_common_genes']:,} shared genes "
        f"(genes centred within each sample and standardised across samples). Grey, arrays removed as re-profiled "
        f"GSE10334 biopsies (median highest r = {ind['removed_best_r_median']:.2f}); blue, arrays kept as "
        f"independent external data ({ind['kept_n']} sites from {ind['kept_patients']} patients; highest r = "
        f"{ind['kept_best_r_max']:.2f}). Dashed line, the highest correlation between biopsies from two different "
        f"GSE10334 patients. The per-array list is provided with the code (GSE16134_duplicate_check.csv).")

    # Table S1
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    heading(doc, "Table S1. Genes in the histone-mark-associated and inflammatory/osteoclast blocks")
    rows = []
    for block, sets, used in [("Histone-mark-associated", ["H3K27ac", "H3K4me3", "H3K27me3", "H3K9me3", "H3K36me3",
                                                            "CHROM"], set(used_epi)),
                              ("Inflammatory/osteoclast", ["INFLAM", "OSTEO"], set(used_clin))]:
        seen = set()
        for i, sname in enumerate(sets):
            genes = [g for g in GENE_SETS[sname] if g not in seen]
            seen.update(genes)
            listed = ", ".join(g if g in used else g + "*" for g in genes)
            n_used = sum(g in used for g in genes)
            rows.append([block if i == 0 else "", sname, SET_DESC[sname], f"{n_used}/{len(genes)}", listed])
    table(doc, ["Block", "Set", "Content", "Used", "Genes"], rows, [1.1, 0.8, 1.6, 0.5, 2.9], size=8)
    doc.add_paragraph(
        f"The histone-mark-associated block contains {m['data']['n_epi']} genes and the inflammatory/osteoclast block "
        f"{m['data']['n_clin']} genes measured in the development cohort. A gene listed in more than one set is shown "
        f"once, in its first set (PCNA under H3K4me3; FOS under H3K27ac, so it is not repeated in the "
        f"inflammatory/osteoclast block). *Not measured in GSE10334 and therefore not used. Set membership follows "
        f"the original study and reflects marks that typically occupy these genes, not histone measurements.")

    # Table S2
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    heading(doc, "Table S2. Hyperparameter search space and the configuration selected on the development cohort")
    space = cfg["search"]["space"]
    final = m["search"]["final"]["best"]
    desc = {"model.epi_hidden": "Hidden layers of the histone-mark-associated encoder",
            "model.dropout_epi": "Dropout in that encoder",
            "model.ode.n_steps": "ODE integration steps",
            "model.ode.horizon": "ODE pseudo-time horizon",
            "model.topology.lam_topo": "Weight of the distance-preservation (topology) loss",
            "train.lr": "Learning rate",
            "train.weight_decay": "Weight decay",
            "loss.traj": "Weight of the ODE trajectory-smoothness loss"}
    rows = [[k, desc.get(k, ""), "; ".join(str(v) for v in vals), str(final.get(k, "–"))] for k, vals in space.items()]
    table(doc, ["Parameter", "Meaning", "Values searched", "Selected"], rows, [1.6, 2.4, 1.6, 1.0], size=8)
    doc.add_paragraph(
        f"Random search with {cfg['search']['n_trials']} configurations per training set, each scored by "
        f"{cfg['search']['inner_folds']}-fold patient-grouped inner cross-validation; the search was repeated inside "
        f"every outer fold, so the selected values differ between folds. The column 'Selected' shows the "
        f"configuration chosen on the whole development cohort for the final model (inner AUROC "
        f"{m['search']['final']['best_inner_auroc']:.3f}). Fixed settings: AdamW optimiser with cosine learning-rate decay, up to "
        f"{cfg['train']['max_epochs']} epochs with early stopping (patience {cfg['train']['patience']}), balanced "
        f"class weights, ensembles of {len(cfg['train']['seeds'])} seeds. Conventional models were tuned over their own "
        f"grids with the same grouped inner cross-validation (see code).")

    # Table S3
    new = doc.add_section()
    landscape(new)
    heading(doc, "Table S3. TRIPOD+AI checklist",
            "Item numbers and topics follow the TRIPOD+AI statement (Collins GS, et al. BMJ. 2024;385:e078378); "
            "topics are abbreviated. The study both develops and evaluates a model, so all items apply.")
    table(doc, ["Section", "Item", "Checklist topic", "Where reported / response"], ITEMS, [1.4, 0.5, 3.0, 4.4],
          size=8)

    out = os.path.join(HERE, "TopoEpi_v2_Supplementary.docx")
    doc.save(out)
    print("Saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
