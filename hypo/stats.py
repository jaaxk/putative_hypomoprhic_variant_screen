"""Advisory significance layer for the band purity sweep.

With ``min_targets`` as low as 5 and a two-sided band sweep across thousands of
readouts, some "pure" bands will appear by chance. This module builds a family-wise
(max-statistic) permutation null so each readout's best-band score gets a p-value that
is already corrected for the multiple comparisons *within its readout family*.

Why per-family, not one global null: the raw-embedding-dimension families alone are
~1200-1280 mostly-noise readouts each; a single global max-over-everything null would
be dominated by the best noise dim and would unfairly raise the bar for the few dozen
semantically meaningful readouts (LLR, classifier logits, probe predictions, distances).
Each family gets its own null: "the best purity you'd find by chance among this many
readouts of this kind, at this sample size." This is advisory -- reported, never gating.
"""

import numpy as np
from tqdm import tqdm


def permutation_null_by_family(binned_readouts, families, y_hypo, min_targets,
                               confidence, n_permutations, seed):
    """Return {family -> sorted np.ndarray of best-Wilson-by-chance, one per permutation}.

    binned_readouts: list of BinnedReadout|None aligned with `families`.
    families: sequence of family tags (str) aligned with `binned_readouts`.
    y_hypo: (N,) 0/1 positive indicator over the universe (permuted each iteration).
    """
    families = np.asarray(families)
    fam_names = sorted(set(families.tolist()))
    # Precompute, per family, the list of non-None binned readouts.
    fam_readouts = {f: [b for b, fam in zip(binned_readouts, families)
                        if fam == f and b is not None]
                    for f in fam_names}
    for f in fam_names:
        print(f"  family '{f}': {len(fam_readouts[f])} binnable readouts")

    rng = np.random.default_rng(seed)
    null = {f: np.zeros(n_permutations) for f in fam_names}
    y = np.asarray(y_hypo).astype(np.float64)
    for i in tqdm(range(n_permutations), desc="permutation null", unit="perm"):
        yp = rng.permutation(y)
        for f in fam_names:
            best = 0.0
            for b in fam_readouts[f]:
                w = b.best_wilson(yp, min_targets, confidence)
                if w > best:
                    best = w
            null[f][i] = best
    return {f: np.sort(v) for f, v in null.items()}


def perm_p_value(observed_wilson, null_sorted):
    """Family-wise permutation p-value: P(best-by-chance >= observed)."""
    n = len(null_sorted)
    if n == 0 or not np.isfinite(observed_wilson):
        return float("nan")
    return float((1 + np.sum(null_sorted >= observed_wilson)) / (n + 1))


def benjamini_hochberg(pvals):
    """Benjamini-Hochberg FDR q-values for a 1-D array of p-values (NaNs pass through)."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    finite = np.where(np.isfinite(p))[0]
    if finite.size == 0:
        return q
    pf = p[finite]
    order = np.argsort(pf)
    m = pf.size
    ranked = pf[order]
    qf = ranked * m / (np.arange(1, m + 1))
    # enforce monotonicity from the largest p downward
    qf = np.minimum.accumulate(qf[::-1])[::-1]
    qf = np.clip(qf, 0, 1)
    out = np.empty(m)
    out[order] = qf
    q[finite] = out
    return q


def assign_significance(records, null_by_family, wilson_key="wilson_lb",
                        family_key="family"):
    """Add 'perm_p' and 'fdr_q' to each record dict in place. Records with no valid band
    (missing wilson) get NaNs. FDR is computed across all records with a p-value."""
    for r in records:
        w = r.get(wilson_key, None)
        fam = r.get(family_key)
        if w is None or fam not in null_by_family:
            r["perm_p"] = float("nan")
        else:
            r["perm_p"] = perm_p_value(w, null_by_family[fam])
    q = benjamini_hochberg([r["perm_p"] for r in records])
    for r, qi in zip(records, q):
        r["fdr_q"] = float(qi)
    return records
