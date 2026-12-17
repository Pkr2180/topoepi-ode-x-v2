"""Load deduplicated cohorts, build the two gene-set branches, harmonise across platforms.

Labels are the clinical site status deposited in GEO (Diseased = BoP + PPD > 3 mm + CAL > 2 mm).
No expression value is used to make a label, so input features cannot define the outcome.
"""
import hashlib
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# Gene sets copied verbatim from the original study (analysis/build_data.py) so the
# feature space is the published one; only the labels and the evaluation change.
GENE_SETS = {
    "H3K27ac": ['RUNX2', 'SP7', 'DLX5', 'DLX3', 'MSX2', 'BMP2', 'BMP4', 'WNT3A', 'FOS', 'JUN', 'EGR1',
                'KLF4', 'SOX9', 'TWIST1', 'SNAI1', 'SNAI2', 'COL1A1', 'COL1A2', 'COL3A1', 'FN1', 'POSTN',
                'SPARC', 'BGN', 'DCN', 'ALPL', 'BGLAP', 'SPP1', 'IBSP'],
    "H3K4me3": ['MYC', 'CCND1', 'PCNA', 'CDK4', 'CDK6', 'RB1', 'TP53', 'MDM2', 'GAPDH', 'ACTB', 'RPL13A',
                'HMBS', 'HPRT1', 'TBP', 'SDHA', 'POLR2A', 'RPLP0', 'UBC', 'YWHAZ', 'PGK1'],
    "H3K27me3": ['HOXA1', 'HOXA2', 'HOXA3', 'HOXA5', 'HOXB1', 'HOXB2', 'HOXB4', 'HOXC4', 'HOXC6', 'HOXD3',
                 'HOXD4', 'PAX3', 'PAX6', 'PAX7', 'SIX1', 'SIX2', 'LHX1', 'LHX2', 'NKX2-5', 'ISL1',
                 'NEUROG1', 'NEUROG2', 'OLIG1', 'OLIG2'],
    "H3K9me3": ['ZNF554', 'ZNF555', 'ZNF556', 'ZNF557', 'ZNF558', 'ZNF559', 'ZNF560', 'ZNF561', 'ZNF562',
                'ZNF563', 'ZNF564', 'ZNF565', 'TRIM28', 'SETDB1', 'SUV39H1', 'SUV39H2', 'KDM4A', 'KDM4B',
                'HP1BP3', 'CBX5', 'CBX1', 'CBX3'],
    "H3K36me3": ['SETD2', 'NSD1', 'NSD2', 'WHSC1L1', 'KDM2A', 'KDM2B', 'DNMT3A', 'DNMT3B', 'MSH6', 'MSH2',
                 'MLH1', 'PMS2', 'PCNA', 'RFC2', 'RFC3', 'RFC4', 'RFC5', 'POLD1', 'POLE'],
    "CHROM": ['CTCF', 'DNMT1', 'TET1', 'TET2', 'TET3', 'KAT2A', 'KAT2B', 'EP300', 'CREBBP', 'BRD4',
              'SMARCA4', 'SMARCC1', 'ARID1A', 'CHD1', 'CHD4', 'HDAC1', 'HDAC2', 'HDAC3', 'SIRT1', 'EZH2',
              'KDM6A', 'KDM6B'],
    "INFLAM": ['IL1B', 'IL6', 'TNF', 'IL8', 'CXCL8', 'IL17A', 'IL17F', 'IFNG', 'IL10', 'TGFB1', 'IL1A',
               'IL18', 'IL33', 'CCL2', 'CCL5', 'CXCL10', 'CXCL12', 'PTGS2', 'NOS2', 'NFKB1', 'RELA', 'STAT3',
               'STAT1', 'JAK2', 'TLR2', 'TLR4', 'MYD88', 'NLRP3', 'CASP1', 'IL1RN'],
    "OSTEO": ['TNFSF11', 'TNFRSF11A', 'TNFRSF11B', 'CSF1', 'CSF1R', 'CTSK', 'MMP9', 'ACP5', 'OSCAR',
              'NFATC1', 'FOS', 'MITF', 'DCSTAMP', 'ATP6V0D2', 'OCSTAMP', 'CALCR', 'ITGB3', 'SRC', 'PYK2',
              'TRAF6', 'RANK'],
}
HISTONE_SETS = ("H3K27ac", "H3K4me3", "H3K27me3", "H3K9me3", "H3K36me3", "CHROM")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cohort(cohorts_dir, name):
    ep = os.path.join(cohorts_dir, f"{name}_expr.csv")
    pp = os.path.join(cohorts_dir, f"{name}_pheno.csv")
    expr = pd.read_csv(ep, index_col=0)
    pheno = pd.read_csv(pp, index_col=0)
    expr.index = expr.index.astype(str)
    expr = expr.groupby(level=0).mean()                     # collapse repeated symbols
    pheno = pheno.loc[[c for c in pheno.index if c in expr.columns]]
    expr = expr[pheno.index]
    y = (pheno["condition"].values == "Diseased").astype(int)
    groups = pheno["patient"].astype(str).values
    return {"name": name, "expr": expr, "y": y, "groups": groups, "samples": list(pheno.index),
            "files": {os.path.basename(ep): sha256(ep), os.path.basename(pp): sha256(pp)}}


def branch_genes(set_names):
    """Ordered, de-duplicated gene list (a gene in two sets appears once, in the first)."""
    seen, out = set(), []
    for s in set_names:
        for g in GENE_SETS[s]:
            if g not in seen:
                seen.add(g)
                out.append(g)
    return out


def harmonise(expr, mode):
    """Per-cohort, per-gene standardisation so arrays and RNA-seq share a scale.
    Uses only the cohort's own samples (no label information)."""
    x = expr.values.astype(float)
    if mode == "per_cohort_rank":
        x = np.apply_along_axis(lambda r: (rankdata(r) - 0.5) / len(r), 1, x)
    mu = np.nanmean(x, axis=1, keepdims=True)
    sd = np.nanstd(x, axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return pd.DataFrame((x - mu) / sd, index=expr.index, columns=expr.columns)


def build_matrices(cfg, cohort_names):
    """Return {cohort: dict(Xe, Xc, y, groups, samples)} plus feature bookkeeping.

    The gene list per branch is fixed by the DEVELOPMENT cohort: a gene must be measured there.
    External cohorts missing a gene get `missing_gene_value` (0 = their own mean after harmonising)."""
    d = cfg["data"]
    epi_genes_all = branch_genes(d["branches"]["epi"])
    clin_genes_all = branch_genes(d["branches"]["clin"])
    cohorts = {n: load_cohort(cfg["paths"]["cohorts_dir"], n) for n in cohort_names}
    dev = cohorts[d["development"]]
    epi_genes = [g for g in epi_genes_all if g in dev["expr"].index]
    clin_genes = [g for g in clin_genes_all if g in dev["expr"].index and g not in epi_genes]

    out, coverage, files = {}, {}, {}
    for n, c in cohorts.items():
        h = harmonise(c["expr"], d["harmonize"])

        def take(genes):
            if not genes:
                return np.zeros((h.shape[1], 0), dtype=np.float32)
            m = h.reindex(genes)
            m = m.fillna(d["missing_gene_value"])
            return m.T.values.astype(np.float32)

        out[n] = {"Xe": take(epi_genes), "Xc": take(clin_genes), "y": c["y"],
                  "groups": c["groups"], "samples": c["samples"]}
        present = set(c["expr"].index)
        coverage[n] = {
            "epi_genes_present": int(sum(g in present for g in epi_genes)),
            "clin_genes_present": int(sum(g in present for g in clin_genes)),
            "n_samples": int(len(c["y"])), "n_diseased": int(c["y"].sum()),
            "n_healthy": int((1 - c["y"]).sum()), "n_patients": int(len(set(c["groups"]))),
        }
        files.update(c["files"])
    info = {"epi_genes": epi_genes, "clin_genes": clin_genes,
            "n_epi": len(epi_genes), "n_clin": len(clin_genes),
            "coverage": coverage, "input_sha256": files,
            "label_definition": "GEO clinical site status; Diseased = BoP + PPD>3 mm + CAL>2 mm; "
                                "no expression used to define labels"}
    return out, info
