"""Load the variant universe and its 3-class labels for a hypomorph-triage screen.

Context: BRCA2 hypomorph triage. The analysis universe is three mutually exclusive
classes -- suspected hypomorphs (the positives we are trying to validate), plus a
pathogenic and a benign background -- against which we look for "pure" hypomorph
regions in a battery of 1-D readouts.

Two input files define the universe (both gene-agnostic in shape, so another gene
plugs in by pointing the config at its own equivalents):

  * a positives CSV: one column listing the suspected-hypomorph variants (authoritative
    for the positive class), e.g. brca2_panelC_hypomorphic.csv;
  * a ragged 3-class CSV with columns like ``benign,hypomorphic,pathogenic`` where each
    column is an independent, NaN-padded list of variant ids, e.g.
    brca2_panelC_and_6k_3class.csv.

A variant is parsed as ``<WT><pos><MUT>`` (e.g. ``Y3035S``). The positives list wins
any class conflict (a variant present in the hypomorph list is labelled ``hypo`` and
removed from path/benign); a variant appearing in BOTH path and benign is dropped as
ambiguous with a warning.
"""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Protein-level single substitution, e.g. "Y3035S".
_VARIANT_RX = re.compile(r"^([A-Z])(\d+)([A-Z])$")

CLASSES = ("hypo", "path", "benign")


@dataclass
class VariantUniverse:
    """The labelled analysis universe for one gene."""

    variant_id: np.ndarray   # (N,) str,  e.g. "Y3035S"
    gene: str
    cls: np.ndarray          # (N,) str in {"hypo","path","benign"}
    wt_aa: np.ndarray        # (N,) str
    position: np.ndarray     # (N,) int (1-based)
    mut_aa: np.ndarray       # (N,) str
    anchor_id: str           # the confirmed-positive anchor, e.g. "Y3035S" (may be "")

    def n(self):
        return len(self.variant_id)

    @property
    def is_hypo(self):
        return self.cls == "hypo"

    @property
    def is_path(self):
        return self.cls == "path"

    @property
    def is_benign(self):
        return self.cls == "benign"

    @property
    def is_anchor(self):
        return self.variant_id == self.anchor_id

    def counts(self):
        return {c: int((self.cls == c).sum()) for c in CLASSES}


def parse_variant(variant_str):
    """Return (wt_aa, pos_1based, mut_aa) or None if not a simple substitution."""
    m = _VARIANT_RX.match(str(variant_str).strip())
    if not m:
        return None
    return m.group(1), int(m.group(2)), m.group(3)


def _clean_variant_list(series):
    """Drop NaN/blank/non-substitution entries; return an ordered unique list."""
    out, seen = [], set()
    for v in series.dropna().astype(str):
        v = v.strip()
        if not v or v in seen:
            continue
        if parse_variant(v) is None:
            continue
        seen.add(v)
        out.append(v)
    return out


def load_universe(positives_csv, positives_col, three_class_csv, class_cols, gene,
                  anchor_id=""):
    """Build the labelled universe from a positives CSV + a ragged 3-class CSV.

    positives_csv/positives_col: authoritative suspected-hypomorph list.
    three_class_csv/class_cols: dict mapping class name -> column, e.g.
        {"hypo": "hypomorphic", "path": "pathogenic", "benign": "benign"}.
    anchor_id: the one literature-confirmed positive to track (e.g. "Y3035S").
    """
    pos_df = pd.read_csv(positives_csv)
    if positives_col not in pos_df.columns:
        raise ValueError(f"{positives_csv} has no column '{positives_col}'. "
                         f"Columns: {list(pos_df.columns)}")
    hypo = _clean_variant_list(pos_df[positives_col])
    hypo_set = set(hypo)

    tri = pd.read_csv(three_class_csv)
    for c in class_cols.values():
        if c not in tri.columns:
            raise ValueError(f"{three_class_csv} has no column '{c}'. "
                             f"Columns: {list(tri.columns)}")

    # Positives from the authoritative list are always "hypo"; the 3-class file's
    # hypomorphic column is cross-checked but the positives list wins.
    path = set(_clean_variant_list(tri[class_cols["path"]]))
    benign = set(_clean_variant_list(tri[class_cols["benign"]]))
    tri_hypo = set(_clean_variant_list(tri[class_cols["hypo"]]))

    extra = tri_hypo - hypo_set
    if extra:
        print(f"  NOTE: {len(extra)} variants in the 3-class hypomorphic column are not in "
              f"the positives list; treating them as hypo too: {sorted(extra)[:5]}...")
    hypo_set |= tri_hypo

    # Resolve overlaps: hypo wins over path/benign; path/benign conflicts are dropped.
    conflict = (path & benign) - hypo_set
    if conflict:
        print(f"  WARNING: {len(conflict)} variants are in BOTH path and benign; dropping as "
              f"ambiguous: {sorted(conflict)[:5]}...")
    path = path - hypo_set - conflict
    benign = benign - hypo_set - conflict

    if anchor_id and anchor_id not in hypo_set:
        print(f"  WARNING: anchor '{anchor_id}' is not in the hypomorph set.")

    records = ([(v, "hypo") for v in sorted(hypo_set)]
               + [(v, "path") for v in sorted(path)]
               + [(v, "benign") for v in sorted(benign)])

    vids, clss, wts, poss, muts = [], [], [], [], []
    skipped = []
    for v, c in records:
        parsed = parse_variant(v)
        if parsed is None:
            skipped.append(v)
            continue
        wt_aa, pos, mut_aa = parsed
        vids.append(v)
        clss.append(c)
        wts.append(wt_aa)
        poss.append(pos)
        muts.append(mut_aa)
    if skipped:
        print(f"  Skipped {len(skipped)} unparseable variants.")

    uni = VariantUniverse(
        variant_id=np.array(vids),
        gene=gene,
        cls=np.array(clss),
        wt_aa=np.array(wts),
        position=np.array(poss, dtype=int),
        mut_aa=np.array(muts),
        anchor_id=anchor_id,
    )
    c = uni.counts()
    print(f"Universe '{gene}': {uni.n()} variants -- hypo={c['hypo']}, path={c['path']}, "
          f"benign={c['benign']}; anchor '{anchor_id}' present={bool(uni.is_anchor.any())}")
    return uni
