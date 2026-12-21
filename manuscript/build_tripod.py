"""Table S3: TRIPOD+AI checklist (Collins et al., BMJ 2024;385:e078378) completed for this manuscript.
Item numbers and topics follow the published checklist; the right-hand column says where each item is reported.
  py -3.12 build_tripod.py      ->  manuscript/TableS3_TRIPOD_AI_checklist.docx
"""
import os

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))

ITEMS = [
    ("Title", "1", "Study type, target population and outcome", "Title: target population (gingival sites) and outcome (periodontitis-affected vs healthy); study type (development with internal and external validation) stated in Abstract, Methods"),
    ("Abstract", "2", "Abstract (TRIPOD+AI for Abstracts)", "Abstract (Aim, Methods, Results, Conclusion)"),
    ("Introduction", "3a", "Healthcare context, rationale, existing models", "Introduction, paragraphs 1–2"),
    ("", "3b", "Target population, intended purpose and users", "Introduction, paragraphs 1–2 (gingival sites of adults with periodontitis); Limitations (research tool, not intended for clinical use)"),
    ("", "3c", "Known health inequalities", "Not addressed: no sociodemographic data were available (Methods, Reporting; Limitations)"),
    ("", "4", "Objectives (development and/or validation)", "Introduction, final paragraph"),
    ("Methods", "5a", "Data sources for development and evaluation; representativeness", "Methods, Cohorts and outcome; Table 1"),
    ("", "5b", "Dates of data collection", "Methods, Cohorts and outcome (accrual dates not reported in the deposited data; source studies 2008–2024)"),
    ("", "6a", "Setting, number and location of centres", "Methods, Cohorts and outcome (one centre per cohort: USA, USA, Republic of Korea, Japan)"),
    ("", "6b", "Eligibility criteria", "Methods, Cohorts and outcome (as defined by the source studies; exclusions listed)"),
    ("", "6c", "Treatments received", "Methods, Cohorts and outcome (not recorded in the deposited data; not modelled)"),
    ("", "7", "Data pre-processing and quality checking", "Methods, Features (per-cohort standardisation) and Cohorts and outcome (duplicate-biopsy check, Figure S1; SHA-256 checksums)"),
    ("", "8a", "Outcome definition, time horizon, assessment", "Methods, Cohorts and outcome (clinical site status at biopsy; diagnostic)"),
    ("", "8b", "Qualifications of outcome assessors", "Not reported by the source studies (clinical examination by the original investigators)"),
    ("", "8c", "Blinding of outcome assessment", "Outcome was recorded clinically before and independently of expression profiling"),
    ("", "9a", "Choice and pre-selection of predictors", "Methods, Features (two predefined gene blocks, unchanged from the original model); Table S1"),
    ("", "9b", "Definition and measurement of predictors", "Methods, Features; Table S1 (gene lists); Table 1 (gene coverage per cohort)"),
    ("", "9c", "Qualifications of predictor assessors", "Not applicable (laboratory expression measurements)"),
    ("", "10", "Study size", "Methods, Validation design (all available public data; no formal calculation; precision shown by confidence intervals)"),
    ("", "11", "Missing data", "Methods, Features (unmeasured genes set to cohort mean; no missing outcomes)"),
    ("", "12a", "Use of data (partitioning)", "Methods, Validation design (patient-grouped repeated cross-validation; external cohorts held out)"),
    ("", "12b", "Handling of predictors", "Methods, Features (per-cohort z-score standardisation)"),
    ("", "12c", "Model type, building steps, tuning, internal validation", "Methods, TopoEpi-ODE-X and Validation design; Table S2 (search space and selected configuration)"),
    ("", "12d", "Heterogeneity across clusters", "Results, External validation; Table 3 (performance reported per cohort)"),
    ("", "12e", "Performance measures and model comparison", "Methods, Statistics (AUROC, AUPRC, Brier, ECE; paired patient-clustered bootstrap; no multiplicity adjustment)"),
    ("", "12f", "Model updating", "None (Methods, Validation design: no recalibration)"),
    ("", "12g", "How predictions were calculated for evaluation", "Methods, Validation design (final fitted models; code, Code availability statement)"),
    ("", "13", "Class imbalance methods", "Methods, Validation design (balanced class weights; no recalibration)"),
    ("", "14", "Fairness approaches", "Not possible: no sociodemographic data (Methods, Reporting; Limitations)"),
    ("", "15", "Model output and thresholds", "Methods, TopoEpi-ODE-X (probability) and Validation design (Youden threshold on development out-of-fold predictions)"),
    ("", "16", "Differences between development and evaluation data", "Methods, Cohorts and outcome (platforms, case definitions); Table 1"),
    ("", "17", "Ethical approval and consent", "Methods, Cohorts and outcome (public de-identified data; approvals in source studies)"),
    ("Open science", "18a", "Funding", "Title page; Acknowledgements (none)"),
    ("", "18b", "Conflicts of interest", "Title page; Acknowledgements (none)"),
    ("", "18c", "Protocol", "Methods, Reporting (no protocol prepared)"),
    ("", "18d", "Registration", "Methods, Reporting (not registered)"),
    ("", "18e", "Data sharing", "Data availability statement"),
    ("", "18f", "Code sharing", "Code availability statement"),
    ("Patient and public involvement", "19", "Patient and public involvement", "Methods, Reporting (none)"),
    ("Results", "20a", "Flow of participants, numbers with and without outcome", "Methods, Cohorts and outcome (exclusions); Table 1"),
    ("", "20b", "Characteristics per data source", "Table 1 (sites, patients, outcome counts, gene coverage); demographics not available"),
    ("", "20c", "Comparison of predictor distributions, development vs evaluation", "Table 1 (gene coverage); predictors standardised within cohort, so distributions are aligned by design"),
    ("", "21", "Participants and events in each analysis", "Table 1; Tables 2–3"),
    ("", "22", "Full model specification", "Methods, TopoEpi-ODE-X; Table S2; Code availability statement (code and configuration)"),
    ("", "23a", "Performance with confidence intervals; subgroups", "Tables 2–3; Figures 1 and 3 (subgroups not available)"),
    ("", "23b", "Heterogeneity across clusters", "Results, External validation; Table 3"),
    ("", "24", "Model updating results", "Not applicable (no updating)"),
    ("Discussion", "25", "Overall interpretation", "Discussion, paragraphs 1–7"),
    ("", "26", "Limitations", "Discussion, Limitations"),
    ("", "27a", "Handling poor-quality or unavailable inputs in practice", "Methods, Features (unmeasured genes set to cohort mean); model is a research tool, not intended for clinical use (Limitations)"),
    ("", "27b", "User interaction and expertise required", "Not intended for clinical users at this stage (Limitations; Clinical relevance box)"),
    ("", "27c", "Next steps for research", "Discussion, paragraphs 3, 5 and 7 (longitudinal sampling, direct chromatin profiling, compact gene panel tested prospectively)"),
]


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    tcPr.append(s)


def main():
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(0.8))
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)
    p = doc.add_paragraph()
    r = p.add_run("Table S3. TRIPOD+AI checklist")
    r.bold, r.font.size = True, Pt(12)
    doc.add_paragraph("Item numbers and topics follow the TRIPOD+AI statement (Collins GS, Moons KGM, Dhiman P, et al. "
                      "BMJ 2024; 385: e078378). Topics are abbreviated; see the statement for the full wording. "
                      "The study both develops and evaluates a model, so all items apply.")
    widths = [Inches(1.5), Inches(0.5), Inches(3.2), Inches(4.2)]
    t = doc.add_table(rows=1, cols=4)
    t.style = "Table Grid"
    t.autofit = False
    for i, h in enumerate(["Section", "Item", "Checklist topic", "Where reported / response"]):
        c = t.rows[0].cells[i]
        c.text = ""
        rr = c.paragraphs[0].add_run(h); rr.bold = True
        shade(c, "D9E2F3")
    for row in ITEMS:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = v
    grid = t._tbl.tblGrid
    for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths[i].inches * 1440)))
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = w
    out = os.path.join(HERE, "TableS3_TRIPOD_AI_checklist.docx")
    doc.save(out)
    print("Saved", out, "-", len(ITEMS), "items")


if __name__ == "__main__":
    main()
