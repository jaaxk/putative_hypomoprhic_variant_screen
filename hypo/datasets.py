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


def load_clinvar(clinvar_csv, light=True):
    """Load the multi-gene ClinVar path/benign table. `DMS_score_bin` encodes the label."""
    return load_selection_type(clinvar_csv, light=light).reset_index(drop=True)


# --- WT target sequences (to reconstruct training variants without mutated_sequence) ---
_SINGLE_SUB_RX = None


def load_target_seqs_dms(dms_substitutions_csv):
    """DMS_id -> target_seq (WT) from the ProteinGym metadata."""
    df = pd.read_csv(dms_substitutions_csv, usecols=["DMS_id", "target_seq"])
    return dict(zip(df["DMS_id"], df["target_seq"]))


def load_target_seqs_uniprot(pb_metadata_csv):
    """UniProt_ID -> target_seq (WT) for ClinVar genes."""
    df = pd.read_csv(pb_metadata_csv, usecols=["UniProt_ID", "target_seq"])
    return dict(zip(df["UniProt_ID"], df["target_seq"]))


def _is_single_sub(mutant):
    import re
    global _SINGLE_SUB_RX
    if _SINGLE_SUB_RX is None:
        _SINGLE_SUB_RX = re.compile(r"^[A-Z]\d+[A-Z]$")
    return isinstance(mutant, str) and bool(_SINGLE_SUB_RX.match(mutant.strip()))


def subsample_per_group(df, group_col, per_group, seed, total_max=None):
    """Keep at most `per_group` single-substitution rows per group (e.g. per dms_id), then
    optionally cap the pooled total at `total_max` (random subsample). This bounds the GPU
    cost for selection types with many assays while keeping per-assay balance."""
    df = df[df["mutant"].map(_is_single_sub)].copy()
    out = (df.groupby(group_col, group_keys=False)
             .apply(lambda g: g.sample(n=min(len(g), per_group), random_state=seed)))
    out = out.reset_index(drop=True)
    if total_max is not None and len(out) > total_max:
        out = out.sample(n=total_max, random_state=seed).reset_index(drop=True)
    return out


def load_alphamissense(tsv_path):
    """Parse an AlphaMissense per-gene TSV into {variant_str -> pathogenicity score}.
    Variant key is '<aa1><position><aa2>' (e.g. 'Y3035S')."""
    df = pd.read_csv(tsv_path, sep="\t")
    cols = {c.strip(): c for c in df.columns}
    a1 = cols.get("a.a.1")
    pos = cols.get("position")
    a2 = cols.get("a.a.2")
    score = cols.get("pathogenicity score")
    if None in (a1, pos, a2, score):
        raise ValueError(f"AlphaMissense TSV missing expected columns; found {list(df.columns)}")
    keys = df[a1].astype(str) + df[pos].astype(int).astype(str) + df[a2].astype(str)
    out = dict(zip(keys, pd.to_numeric(df[score], errors="coerce")))
    print(f"  AlphaMissense: {len(out)} variant scores from {tsv_path}")
    return out


def subsample_rows(df, max_rows, seed):
    """Random subsample of single-substitution rows, capped at max_rows."""
    df = df[df["mutant"].map(_is_single_sub)].copy()
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed)
    return df.reset_index(drop=True)
