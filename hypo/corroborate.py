"""Per-variant corroboration: how many independent readouts flag each hypomorph.

Context: BRCA2 hypomorph triage. A single pure band is weak evidence; a hypomorph that
lands inside the pure band of many *independent* readouts is a stronger experimental
candidate. To avoid a big correlated family (e.g. OF encoded as dim/classifier/probe/
centroid/axis) dominating the count, corroboration is measured two ways:

  family_vote : number of distinct readout FAMILIES whose single best (highest Wilson LB)
                pure band contains the variant -- coarse, robust, one vote per family.
  topk_hits   : number of the top-K ranked pure bands (across all readouts) that contain
                the variant -- granular, but can double-count collinear readouts.

The shortlist ranks hypomorphs by family_vote, then topk_hits, with the confirmed anchor
(Y3035S) highlighted for reference.
"""

import numpy as np
import pandas as pd


def compute(screen_data, records, top_k):
    """records: list of dicts with keys 'name','family','wilson_lb','membership' (bool array
    over the universe) for readouts that produced a valid band. Returns (per_variant_df,
    shortlist_df) where shortlist_df is the hypomorphs sorted by corroboration."""
    valid = [r for r in records if r.get("membership") is not None
             and np.isfinite(r.get("wilson_lb", np.nan))]
    N = screen_data.values.shape[0]

    # best readout per family (by Wilson LB) -> one vote each
    best_by_family = {}
    for r in valid:
        fam = r["family"]
        if fam not in best_by_family or r["wilson_lb"] > best_by_family[fam]["wilson_lb"]:
            best_by_family[fam] = r
    family_vote = np.zeros(N, dtype=int)
    family_hits = [[] for _ in range(N)]
    for fam, r in best_by_family.items():
        m = r["membership"]
        family_vote[m] += 1
        for i in np.where(m)[0]:
            family_hits[i].append(fam)

    # top-K readouts overall
    ranked = sorted(valid, key=lambda r: -r["wilson_lb"])[:top_k]
    topk_hits = np.zeros(N, dtype=int)
    topk_names = [[] for _ in range(N)]
    for r in ranked:
        m = r["membership"]
        topk_hits[m] += 1
        for i in np.where(m)[0]:
            topk_names[i].append(r["name"])

    per_variant = pd.DataFrame({
        "variant_id": screen_data.variant_id,
        "cls": screen_data.cls,
        "position": screen_data.position,
        "is_anchor": screen_data.is_anchor,
        "family_vote": family_vote,
        "families": [";".join(sorted(f)) for f in family_hits],
        "topk_hits": topk_hits,
        "topk_readouts": [";".join(n) for n in topk_names],
    })

    shortlist = (per_variant[per_variant["cls"] == "hypo"]
                 .sort_values(["family_vote", "topk_hits"], ascending=False)
                 .reset_index(drop=True))
    return per_variant, shortlist
