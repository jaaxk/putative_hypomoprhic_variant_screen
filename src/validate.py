"""Robustness layer for candidate purity rules.

With ~1280 dimensions x many thresholds screened against a small positive class
(dozens to low hundreds), some "pure" regions will look great by chance alone. Two
independent checks guard against trusting those:

  1. Permutation test (family-wise): shuffle the labels many times, rerun the FULL
     screen each time, and track only the single best Wilson lower bound found per
     shuffle. That builds a null distribution of "the best purity score you'd find by
     chance, given this many dimensions/thresholds and this sample size" -- so each
     real rule's p-value is already corrected for the whole multiple-comparisons
     family, not just treated as an isolated single test.
  2. Split-half replication: repeatedly split the positive class in half and check
     that the SAME rule (same dimension/direction/threshold) still clears a
     (relaxed) support floor and hasn't collapsed in precision on each half
     independently. A rule that only "worked" due to a handful of idiosyncratic
     points won't survive this.

A rule is `validated` iff it replicates AND its permutation p-value clears `alpha`.
"""

import numpy as np
from tqdm import tqdm

from src.purity import scan_dimension


def _best_wilson_under_permutation(spaces, labels, min_support, confidence, rng):
    permuted = rng.permutation(labels)
    best = 0.0
    for X in spaces.values():
        for d in range(X.shape[1]):
            for r in scan_dimension(X[:, d], permuted, min_support, confidence):
                if r["wilson_lb"] > best:
                    best = r["wilson_lb"]
    return best


def permutation_null(spaces, labels, min_support, confidence, n_permutations, seed):
    """Return the sorted array of best-Wilson-lower-bound-by-chance, one per permutation."""
    rng = np.random.default_rng(seed)
    null_best = np.empty(n_permutations)
    for i in tqdm(range(n_permutations), desc="permutation null", unit="perm"):
        null_best[i] = _best_wilson_under_permutation(spaces, labels, min_support, confidence, rng)
    return np.sort(null_best)


def assign_perm_p(rules, null_sorted):
    n = len(null_sorted)
    for r in rules:
        r["perm_p"] = float((1 + np.sum(null_sorted >= r["wilson_lb"])) / (n + 1))
    return rules


def split_half_replicates(values, labels, rule, min_support, support_frac,
                           precision_floor_frac, n_seeds, seed):
    """Does `rule` (a fixed direction/threshold) still hold up when the positive class
    is randomly halved, `n_seeds` independent times? "Holds up" = in BOTH halves, the
    fixed threshold still captures >= min_support * support_frac positives at >=
    precision * precision_floor_frac. Passes if a majority of seeds hold up in both
    halves.
    """
    threshold, direction = rule["threshold"], rule["direction"]
    half_support = max(1, int(np.ceil(min_support * support_frac)))
    precision_floor = rule["precision"] * precision_floor_frac
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    rng = np.random.default_rng(seed)

    n_pass = 0
    for _ in range(n_seeds):
        perm = rng.permutation(pos_idx)
        halves = (perm[: len(perm) // 2], perm[len(perm) // 2:])
        ok = True
        for half in halves:
            idx = np.concatenate([half, neg_idx])
            v, l = values[idx], labels[idx]
            mask = (v >= threshold) if direction == "high" else (v <= threshold)
            tp = int(np.sum(l[mask] == 1))
            fp = int(np.sum(l[mask] == 0))
            if tp < half_support:
                ok = False
                break
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            if precision < precision_floor:
                ok = False
                break
        n_pass += int(ok)
    return n_pass > n_seeds / 2


def validate_rules(dataset, rules, min_support, confidence, n_permutations,
                    n_split_half_seeds, split_half_support_frac,
                    split_half_precision_floor_frac, alpha, seed):
    """Adds 'perm_p', 'replicated', and 'validated' to every rule dict, in place, and
    also returns the (possibly same) list for convenience."""
    print(f"Running {n_permutations} label permutations to build the null distribution...")
    null_sorted = permutation_null(dataset.spaces, dataset.label, min_support, confidence,
                                    n_permutations, seed)
    rules = assign_perm_p(rules, null_sorted)

    print(f"Running split-half replication ({n_split_half_seeds} seeds) for {len(rules)} candidate rules...")
    for r in tqdm(rules, desc="split-half", unit="rule"):
        values = dataset.spaces[r["space"]][:, r["dim"]]
        r["replicated"] = split_half_replicates(
            values, dataset.label, r, min_support,
            support_frac=split_half_support_frac,
            precision_floor_frac=split_half_precision_floor_frac,
            n_seeds=n_split_half_seeds, seed=seed,
        )
        r["validated"] = bool(r["replicated"] and r["perm_p"] < alpha)
    return rules
