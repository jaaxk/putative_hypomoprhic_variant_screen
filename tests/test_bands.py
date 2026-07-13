import os
import sys

import numpy as np

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from hypo.bands import (
    quantile_bin_edges, assign_bins, BinnedReadout, sweep_readout, band_membership,
)
from hypo.purity import wilson_lower_bound


def _brute_best_band(binned, y_hypo, y_path, y_benign, min_targets, confidence):
    """Reference: loop every (lo, hi) band directly (no prefix sums) and return the best
    Wilson LB of hypo-vs-all precision among bands with >= min_targets hypomorphs."""
    B = binned.B
    k = binned.k
    best = -np.inf
    best_band = None
    for lo in range(B):
        for hi in range(lo, B):
            mask = (k >= lo) & (k <= hi)
            tp = int(y_hypo[mask].sum())
            n = int(mask.sum())
            if tp < min_targets:
                continue
            w = float(wilson_lower_bound(tp, n, confidence))
            if w > best:
                best = w
                best_band = (lo, hi, tp, n)
    return best, best_band


def test_quantile_edges_increasing_and_constant_is_none():
    rng = np.random.default_rng(0)
    vals = rng.standard_cauchy(1000)  # heavy-tailed
    edges = quantile_bin_edges(vals, 50)
    assert edges is not None
    assert np.all(np.diff(edges) > 0)
    assert quantile_bin_edges(np.full(100, 3.0), 50) is None


def test_assign_bins_in_range_and_covers_extremes():
    vals = np.linspace(0, 1, 1000)
    edges = quantile_bin_edges(vals, 20)
    k = assign_bins(vals, edges)
    assert k.min() == 0 and k.max() == len(edges) - 2
    # extreme values still land inside the outer bins
    assert assign_bins(np.array([vals.min(), vals.max()]), edges).tolist() == [0, len(edges) - 2]


def test_sweep_matches_brute_force():
    rng = np.random.default_rng(1)
    n = 800
    values = rng.normal(size=n)
    y_hypo = (rng.random(n) < 0.12).astype(int)
    # split the non-hypo remainder into path/benign
    y_path = ((y_hypo == 0) & (rng.random(n) < 0.3)).astype(int)
    y_benign = ((y_hypo == 0) & (y_path == 0)).astype(int)

    binned = BinnedReadout.build(values, n_bins=40)
    res = sweep_readout(binned, y_hypo, y_path, y_benign, min_targets=5, confidence=0.95)
    brute_best, _ = _brute_best_band(binned, y_hypo, y_path, y_benign, 5, 0.95)
    assert res is not None
    assert abs(res["wilson_lb"] - brute_best) < 1e-9
    # class counts inside the best band are internally consistent
    assert res["n_total"] == res["n_hypo"] + res["n_path"] + res["n_benign"]


def test_sweep_recovers_pure_separable_band():
    rng = np.random.default_rng(2)
    n_hypo, n_bg = 40, 800
    # hypomorphs sit in a tight middle interval; background avoids it -> a band should
    # capture the hypomorphs at ~perfect precision.
    hypo_vals = rng.normal(0.0, 0.05, n_hypo)
    bg_vals = np.concatenate([rng.normal(-3, 0.5, n_bg // 2), rng.normal(3, 0.5, n_bg // 2)])
    values = np.concatenate([hypo_vals, bg_vals])
    y_hypo = np.concatenate([np.ones(n_hypo), np.zeros(n_bg)]).astype(int)
    y_path = np.concatenate([np.zeros(n_hypo), (rng.random(n_bg) < 0.5)]).astype(int)
    y_benign = ((y_hypo == 0) & (y_path == 0)).astype(int)

    binned = BinnedReadout.build(values, n_bins=60)
    res = sweep_readout(binned, y_hypo, y_path, y_benign, min_targets=5, confidence=0.95)
    assert res["precision_all"] > 0.95
    assert res["n_hypo"] >= 20
    # membership mask picks out mostly hypomorphs
    mask = band_membership(binned, res["lo_bin"], res["hi_bin"])
    assert y_hypo[mask].sum() / mask.sum() > 0.95


def test_sweep_min_targets_gate():
    rng = np.random.default_rng(3)
    n = 500
    values = rng.normal(size=n)
    y_hypo = np.zeros(n, dtype=int)
    y_hypo[:3] = 1  # only 3 positives, below min_targets=5
    y_path = np.zeros(n, dtype=int); y_path[3:200] = 1
    y_benign = ((y_hypo == 0) & (y_path == 0)).astype(int)
    binned = BinnedReadout.build(values, n_bins=40)
    assert sweep_readout(binned, y_hypo, y_path, y_benign, min_targets=5, confidence=0.95) is None
