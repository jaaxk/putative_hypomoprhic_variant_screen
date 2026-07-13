import os
import sys

import numpy as np

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from hypo.bands import BinnedReadout, sweep_readout
from hypo.stats import (
    permutation_null_by_family, perm_p_value, benjamini_hochberg, assign_significance,
)


def test_benjamini_hochberg_known_and_monotone():
    p = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    q = benjamini_hochberg(p)
    # smallest q = 0.05*5/5*... BH: q_i = p_i * m / i, then monotone from top
    assert np.all(np.diff(q) >= -1e-12)  # non-decreasing with p
    assert np.all(q <= 1.0)
    # NaNs pass through
    q2 = benjamini_hochberg(np.array([np.nan, 0.01, np.nan]))
    assert np.isnan(q2[0]) and np.isnan(q2[2]) and np.isfinite(q2[1])


def test_permutation_null_flags_noise_vs_signal():
    rng = np.random.default_rng(0)
    n = 900
    y_hypo = (np.arange(n) < 100).astype(int)  # first 100 are hypomorphs
    y_path = ((y_hypo == 0) & (rng.random(n) < 0.4)).astype(int)
    y_benign = ((y_hypo == 0) & (y_path == 0)).astype(int)

    # A strongly separable readout: hypomorphs in a tight interval.
    signal = np.empty(n)
    signal[:100] = rng.normal(0.0, 0.05, 100)
    signal[100:] = np.concatenate([rng.normal(-3, 0.4, (n - 100) // 2),
                                   rng.normal(3, 0.4, n - 100 - (n - 100) // 2)])
    # A pure-noise readout.
    noise = rng.normal(size=n)

    b_sig = BinnedReadout.build(signal, 50)
    b_noise = BinnedReadout.build(noise, 50)
    binned = [b_sig, b_noise]
    families = ["signal", "noise"]

    null = permutation_null_by_family(binned, families, y_hypo, min_targets=5,
                                      confidence=0.95, n_permutations=200, seed=1)

    sig_res = sweep_readout(b_sig, y_hypo, y_path, y_benign, 5, 0.95)
    noise_res = sweep_readout(b_noise, y_hypo, y_path, y_benign, 5, 0.95)
    p_sig = perm_p_value(sig_res["wilson_lb"], null["signal"])
    p_noise = perm_p_value(noise_res["wilson_lb"], null["noise"])

    assert p_sig < 0.05          # real signal beats its own family's null
    assert p_noise > p_sig        # noise is not significant relative to signal


def test_assign_significance_adds_fields():
    rng = np.random.default_rng(2)
    null = {"f": np.sort(rng.random(100))}
    records = [
        {"family": "f", "wilson_lb": 0.99},
        {"family": "f", "wilson_lb": 0.5},
        {"family": "f"},  # no band
    ]
    assign_significance(records, null)
    assert records[0]["perm_p"] < records[1]["perm_p"]
    assert np.isnan(records[2]["perm_p"])
    assert all("fdr_q" in r for r in records)
