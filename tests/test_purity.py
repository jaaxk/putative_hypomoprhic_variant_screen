import os
import sys

import numpy as np

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from hypo.purity import wilson_lower_bound, scan_dimension, screen_all_dimensions


def test_wilson_lower_bound_matches_known_value():
    # 18/20 = 0.90 raw precision; Wilson 95% LB is a well-known ~0.683 for n=20, k=18.
    lb = wilson_lower_bound(18, 20, confidence=0.95)
    assert 0.65 < lb < 0.72


def test_wilson_lower_bound_zero_n_is_zero():
    assert wilson_lower_bound(0, 0) == 0.0


def test_wilson_lower_bound_penalizes_small_n():
    # 20/20 (small n) should score LOWER than 40/42 (larger n, similar raw precision),
    # since the whole point of the Wilson bound is to not reward tiny samples just
    # because they happen to hit the support floor exactly.
    small = wilson_lower_bound(20, 20)
    large = wilson_lower_bound(40, 42)
    assert small < large


def test_scan_dimension_recovers_separable_high_rule():
    rng = np.random.default_rng(0)
    n_pos, n_neg = 30, 500
    # Positives clustered high, negatives spread low -- a clean 'high' rule should
    # capture (close to) all positives with ~perfect precision.
    pos_vals = rng.normal(5.0, 0.3, size=n_pos)
    neg_vals = rng.normal(0.0, 1.0, size=n_neg)
    values = np.concatenate([pos_vals, neg_vals])
    labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])

    results = scan_dimension(values, labels, min_support=20, confidence=0.95)
    directions = {r["direction"]: r for r in results}
    assert "high" in directions
    high = directions["high"]
    assert high["tp"] >= 20
    assert high["precision"] > 0.95


def test_scan_dimension_respects_min_support():
    rng = np.random.default_rng(1)
    n_pos, n_neg = 5, 500  # fewer positives than min_support
    pos_vals = rng.normal(5.0, 0.1, size=n_pos)
    neg_vals = rng.normal(0.0, 1.0, size=n_neg)
    values = np.concatenate([pos_vals, neg_vals])
    labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])

    results = scan_dimension(values, labels, min_support=20, confidence=0.95)
    assert results == []


def test_scan_dimension_pure_noise_rarely_hits_high_precision():
    rng = np.random.default_rng(2)
    n_pos, n_neg = 135, 1311
    values = rng.normal(0.0, 1.0, size=n_pos + n_neg)  # no signal at all
    labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])

    results = scan_dimension(values, labels, min_support=20, confidence=0.95)
    for r in results:
        # With no real signal, precision should sit near the positive base rate
        # (~9%), nowhere near a "pure" rule.
        assert r["precision"] < 0.5


def test_screen_all_dimensions_tags_space_and_dim_and_sorts_by_wilson_lb():
    rng = np.random.default_rng(3)
    n_pos, n_neg = 30, 300
    labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    noise = rng.normal(0.0, 1.0, size=(n_pos + n_neg, 5))
    signal = np.concatenate([rng.normal(5.0, 0.2, n_pos), rng.normal(0.0, 1.0, n_neg)])
    X = np.column_stack([noise, signal])  # dim 5 is the separable one

    rules = screen_all_dimensions({"proj": X}, labels, min_support=20, confidence=0.95)
    assert all(r["space"] == "proj" for r in rules)
    wilson_lbs = [r["wilson_lb"] for r in rules]
    assert wilson_lbs == sorted(wilson_lbs, reverse=True)
    top = rules[0]
    assert top["dim"] == 5
