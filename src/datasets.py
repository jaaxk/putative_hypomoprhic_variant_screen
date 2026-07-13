"""Loaders for the external DMS / ClinVar datasets used to fit readout models.

These are multi-gene ProteinGym-style CSVs and a ClinVar path/benign table. The heavy
`mutated_sequence` column is skipped wherever we only need variant ids + scores. Used by
both the GPU extraction stage (to know which BRCA2-assay variants to embed) and the CPU
training-artifact stage (to fit classifiers / regression probes / centroids).
"""

import pandas as pd

# Columns present in the ProteinGym selection-type CSVs (mutated_sequence dropped for speed).
_LIGHT_COLS = ["mutant", "DMS_score", "DMS_score_bin", "uniprot_id", "dms_id"]


def load_selection_type(csv_path, light=True):
    """Load a ProteinGym selection-type CSV (Activity/Binding/.../OrganismalFitness).
    Returns a DataFrame; drops `mutated_sequence` when light=True."""
    usecols = None
    if light:
        head = pd.read_csv(csv_path, nrows=0).columns.tolist()
        usecols = [c for c in _LIGHT_COLS if c in head]
        if "coarse_selection_type" in head:
            usecols.append("coarse_selection_type")
    return pd.read_csv(csv_path, usecols=usecols)


def load_of_brca2(of_csv, dms_id):
    """BRCA2 rows of the OrganismalFitness assay (default Erwood).
    Returns DataFrame[mutant, DMS_score, DMS_score_bin] for a single dms_id."""
    df = load_selection_type(of_csv, light=True)
    sub = df[df["dms_id"] == dms_id].copy()
    if sub.empty:
        raise ValueError(f"No rows for dms_id={dms_id!r} in {of_csv}. "
                         f"Example dms_ids: {df['dms_id'].dropna().unique()[:5]}")
    sub = sub.drop_duplicates(subset="mutant")
    print(f"  OF assay '{dms_id}': {len(sub)} variants")
    return sub[["mutant", "DMS_score", "DMS_score_bin"]].reset_index(drop=True)


def load_clinvar(clinvar_csv, drop_gene_uniprot=None, light=True):
    """Load the multi-gene ClinVar path/benign table. `DMS_score_bin`/`DMS_bin_score`
    encodes the label. Optionally drop a gene (by uniprot_id) to avoid same-gene leakage."""
    df = load_selection_type(clinvar_csv, light=light)
    if drop_gene_uniprot:
        before = len(df)
        df = df[df["uniprot_id"] != drop_gene_uniprot].copy()
        print(f"  ClinVar: dropped {before - len(df)} rows for uniprot_id={drop_gene_uniprot}")
    return df.reset_index(drop=True)
