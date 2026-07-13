"""Per-dimension purity/precision screen.

For a single feature (dimension), scans every possible threshold in both directions
(">= t" and "<= t") and finds the threshold that maximizes a minimum-support-gated
precision score. This is the core "does this dimension have a pure positive region"
test, run independently per dimension per embedding space by `screen_all_dimensions`.

Ranking uses the Wilson score lower bound on precision, not raw precision: a rule with
20/20 hits (exactly at the support floor) is noisier than one with 40/42, and raw
precision alone can't tell them apart. The Wilson bound shrinks small/borderline
samples down, so it naturally prefers the more reliable rule.
"""

import numpy as np
from scipy import stats
from tqdm import tqdm


def wilson_lower_bound(k, n, confidence=0.95):
    """Lower bound of the Wilson score confidence interval for a binomial proportion.

    Vectorized: k, n may be scalars or same-shaped arrays. Returns 0 where n == 0.
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        phat = np.where(n > 0, k / n, 0.0)
        denom = 1 + z**2 / np.where(n > 0, n, 1.0)
        center = phat + z**2 / (2 * np.where(n > 0, n, 1.0))
        margin = z * np.sqrt(np.maximum(phat * (1 - phat) / np.where(n > 0, n, 1.0)
                                         + z**2 / (4 * np.where(n > 0, n, 1.0) ** 2), 0.0))
        lb = (center - margin) / denom
    return np.where(n > 0, lb, 0.0)


def scan_dimension(values, labels, min_support, confidence):
    """Find the best '>= t' (direction='high') and '<= t' (direction='low') rule for one
    dimension's values, gated at `tp >= min_support`.

    values: (N,) float array for this one dimension
    labels: (N,) int array, {0, 1} (1 = positive/suspected, 0 = background)

    Returns a list of 0, 1, or 2 rule dicts: {direction, threshold, tp, fp, precision,
    wilson_lb}. Ties in `values` are grouped so the threshold behaves consistently
    (no ambiguous "some points at exactly the threshold value are in, some are out").
    """
    uniq_vals, inverse = np.unique(values, return_inverse=True)
    is_pos = (labels == 1).astype(np.float64)
    is_neg = (labels == 0).astype(np.float64)
    tp_per_val = np.bincount(inverse, weights=is_pos, minlength=len(uniq_vals))
    fp_per_val = np.bincount(inverse, weights=is_neg, minlength=len(uniq_vals))

    # direction 'low': rule is "value <= t" -> cumulative sum ascending over sorted uniques
    tp_cum_lo = np.cumsum(tp_per_val)
    fp_cum_lo = np.cumsum(fp_per_val)
    # direction 'high': rule is "value >= t" -> cumulative sum descending
    tp_cum_hi = np.cumsum(tp_per_val[::-1])[::-1]
    fp_cum_hi = np.cumsum(fp_per_val[::-1])[::-1]

    results = []
    for direction, tp_cum, fp_cum in (
        ("low", tp_cum_lo, fp_cum_lo),
        ("high", tp_cum_hi, fp_cum_hi),
    ):
        n_cum = tp_cum + fp_cum
        valid = tp_cum >= min_support
        if not valid.any():
            continue
        precision = np.divide(tp_cum, n_cum, out=np.zeros_like(tp_cum), where=n_cum > 0)
        wilson = wilson_lower_bound(tp_cum, n_cum, confidence)
        wilson_valid = np.where(valid, wilson, -np.inf)
        best_i = int(np.argmax(wilson_valid))
        if not valid[best_i]:
            continue
        results.append({
            "direction": direction,
            "threshold": float(uniq_vals[best_i]),
            "tp": int(tp_cum[best_i]),
            "fp": int(fp_cum[best_i]),
            "precision": float(precision[best_i]),
            "wilson_lb": float(wilson[best_i]),
        })
    return results


def screen_all_dimensions(spaces, labels, min_support=20, confidence=0.95):
    """Run `scan_dimension` over every dimension of every embedding space.

    spaces: dict[space_name -> (N, D) array]
    Returns a list of rule dicts (each also tagged with 'space' and 'dim'), sorted by
    Wilson lower bound descending.
    """
    rules = []
    for space_name, X in spaces.items():
        n_dims = X.shape[1]
        for d in tqdm(range(n_dims), desc=f"screening {space_name}", unit="dim"):
            for r in scan_dimension(X[:, d], labels, min_support, confidence):
                r["space"] = space_name
                r["dim"] = d
                rules.append(r)
    rules.sort(key=lambda r: (-r["wilson_lb"], -r["precision"], -r["tp"]))
    return rules
