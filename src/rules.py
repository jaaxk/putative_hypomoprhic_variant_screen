"""Combine validated purity rules into a per-variant confirmed/discard call.

A suspected positive (label=1) is "confirmed" if it falls into the pure region of
>= `min_rules_for_confirmed` VALIDATED rules that come from distinct (space, dim)
pairs -- i.e. independent evidence, not just two different thresholds on the same
dimension. This is intentionally conservative: it trades some recall of true
positives for confidence in the ones it does confirm.
"""

import numpy as np
import pandas as pd


def call_variants(dataset, validated_rules, min_rules_for_confirmed=2):
    """validated_rules: list of rule dicts (already filtered to validated==True), each
    with 'space', 'dim', 'direction', 'threshold', 'rule_id'.

    Returns a DataFrame: variant_id, label, n_distinct_rules_satisfied,
    rule_ids (';'-joined), final_call in {'confirmed', 'discard', 'background'}.
    """
    n = dataset.n_variants()
    satisfied_dims = [set() for _ in range(n)]
    satisfied_ids = [[] for _ in range(n)]

    for r in validated_rules:
        vals = dataset.spaces[r["space"]][:, r["dim"]]
        mask = (vals >= r["threshold"]) if r["direction"] == "high" else (vals <= r["threshold"])
        dim_key = (r["space"], r["dim"])
        for i in np.where(mask)[0]:
            satisfied_dims[i].add(dim_key)
            satisfied_ids[i].append(r["rule_id"])

    n_distinct = np.array([len(s) for s in satisfied_dims])
    is_positive = dataset.label == 1
    final_call = np.where(
        is_positive & (n_distinct >= min_rules_for_confirmed), "confirmed",
        np.where(is_positive, "discard", "background"),
    )

    return pd.DataFrame({
        "variant_id": dataset.variant_ids,
        "label": dataset.label,
        "n_distinct_rules_satisfied": n_distinct,
        "rule_ids": [";".join(ids) for ids in satisfied_ids],
        "final_call": final_call,
    })
