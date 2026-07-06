"""Load a standardized variant-embeddings table.

The only contract with the upstream embedding-generation step (e.g.
dms_contrastive/inference/export_hypomorph_embeddings.py) is the file schema:

    variant_id, gene, label, <space>_0, <space>_1, ..., <space>_{D-1}, ...

`label` is binary: 1 = suspected positive (e.g. suspected hypomorph), 0 = background/
other. Any number of embedding spaces can be present (e.g. "proj_*" for a 128-dim
learned projection, "esm_*" for a 1152-dim raw embedding) -- they're discovered from
column name prefixes, so this module has no gene- or model-specific knowledge.
"""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

_COL_RX = re.compile(r"^([a-zA-Z][a-zA-Z0-9]*)_(\d+)$")
_REQUIRED_COLS = {"variant_id", "gene", "label"}


@dataclass
class EmbeddingDataset:
    variant_ids: np.ndarray  # (N,) str
    gene: np.ndarray         # (N,) str
    label: np.ndarray        # (N,) int, {0, 1}
    spaces: dict              # space_name -> (N, D_space) float64 array

    def n_variants(self):
        return len(self.variant_ids)

    def space_names(self):
        return sorted(self.spaces.keys())


def load_embeddings(path):
    """Read a variant-embeddings parquet/CSV and return an EmbeddingDataset."""
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)

    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Embeddings file {path} missing required columns: {sorted(missing)}")

    space_cols = {}
    for col in df.columns:
        if col in _REQUIRED_COLS:
            continue
        m = _COL_RX.match(col)
        if not m:
            raise ValueError(
                f"Unrecognized column '{col}' in {path} -- expected '<space>_<dim_index>' "
                f"or one of {sorted(_REQUIRED_COLS)}"
            )
        space, idx = m.group(1), int(m.group(2))
        space_cols.setdefault(space, []).append((idx, col))

    spaces = {}
    for space, pairs in sorted(space_cols.items()):
        pairs.sort(key=lambda p: p[0])
        idxs = [p[0] for p in pairs]
        if idxs != list(range(len(idxs))):
            raise ValueError(
                f"Embedding space '{space}' in {path} has non-contiguous dim indices "
                f"(expected 0..{len(idxs) - 1}, got e.g. {idxs[:5]})"
            )
        cols = [p[1] for p in pairs]
        arr = df[cols].to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(f"Embedding space '{space}' in {path} contains NaN/inf values.")
        spaces[space] = arr

    label = df["label"].to_numpy()
    uniq = set(np.unique(label).tolist())
    if not uniq <= {0, 1}:
        raise ValueError(f"'label' column in {path} must be binary 0/1, found {sorted(uniq)}")

    n_pos = int((label == 1).sum())
    n_neg = int((label == 0).sum())
    print(f"Loaded {len(df)} variants from {path}")
    print(f"  label=1 (suspected positive): {n_pos}   label=0 (background): {n_neg}")
    for space, arr in spaces.items():
        print(f"  space '{space}': {arr.shape[1]} dims")

    return EmbeddingDataset(
        variant_ids=df["variant_id"].to_numpy(),
        gene=df["gene"].to_numpy(),
        label=label.astype(int),
        spaces=spaces,
    )
