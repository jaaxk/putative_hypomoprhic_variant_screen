"""Two-sided band purity sweep over 1-D readouts.

For one readout (a single 1-D score per variant), we quantile-bin the values and then
consider every contiguous band of bins ``[lo, hi]``. Each band defines a candidate
"pure hypomorph region"; we score it by the precision of the positive (hypomorph)
class inside it, gated at ``min_targets`` hypomorphs, and rank by the Wilson score
lower bound on that precision (so a 5/5 band is discounted relative to a 40/42 band).

Why bins + prefix sums: a naive 2-D (lo, hi) sweep is O(B^2) per readout, but with
cumulative counts every band's (TP, N) is two subtractions, so the whole (B, B) grid
is vectorized. Crucially, the bin index of each variant does NOT depend on the labels,
so the permutation null (src/stats.py) reuses the same binning and only re-bincounts a
shuffled positive-indicator -- making thousands of readouts x hundreds of shuffles fast.

Quantile (equal-frequency) edges are used rather than equal-width: ESM delta dimensions
are heavy-tailed and equal-width bins would pile ~all variants into one bin.
"""

from dataclasses import dataclass

import numpy as np

from hypo.purity import wilson_lower_bound

# Cache of upper-triangular (lo, hi) index grids keyed by B, so we don't rebuild them
# for every readout/permutation.
_GRID_CACHE = {}


def _lohi_grid(B):
    if B not in _GRID_CACHE:
        lo = np.arange(B)[:, None]
        hi = np.arange(B)[None, :]
        _GRID_CACHE[B] = (lo, hi, hi >= lo)
    return _GRID_CACHE[B]


def quantile_bin_edges(values, n_bins):
    """Equal-frequency bin edges. Returns a strictly increasing edge array (length B+1,
    B <= n_bins after de-duping tied quantiles), or None if the readout is constant/
    unbinnable (fewer than 2 distinct values)."""
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0 or np.unique(finite).size < 2:
        return None
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(finite, qs)
    edges = np.unique(edges)  # collapse tied quantiles (heavy-tailed / discrete readouts)
    if edges.size < 2:
        return None
    # Nudge the outer edges so min/max values land inside the first/last bin.
    edges[0] = np.nextafter(edges[0], -np.inf)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    return edges


def assign_bins(values, edges):
    """Map values to bin indices in [0, B-1]. Non-finite values map to -1 (excluded)."""
    values = np.asarray(values, dtype=np.float64)
    B = len(edges) - 1
    k = np.searchsorted(edges, values, side="right") - 1
    k = np.clip(k, 0, B - 1)
    k[~np.isfinite(values)] = -1
    return k.astype(int)


@dataclass
class BinnedReadout:
    """A readout after label-independent binning (reused across the null)."""

    k: np.ndarray        # (N,) bin index in [0, B-1], or -1 if excluded
    edges: np.ndarray    # (B+1,)
    B: int
    Nc: np.ndarray       # (B+1,) cumulative total count per bin boundary
    valid_mask: np.ndarray  # (N,) bool, k >= 0

    @classmethod
    def build(cls, values, n_bins):
        edges = quantile_bin_edges(values, n_bins)
        if edges is None:
            return None
        k = assign_bins(values, edges)
        B = len(edges) - 1
        valid = k >= 0
        n_bin = np.bincount(k[valid], minlength=B)
        Nc = np.concatenate([[0], np.cumsum(n_bin)])
        return cls(k=k, edges=edges, B=B, Nc=Nc, valid_mask=valid)

    def _cum_counts(self, indicator):
        """Cumulative counts of a 0/1 indicator over bins -> (B+1,) prefix sums."""
        c = np.bincount(self.k[self.valid_mask],
                        weights=indicator[self.valid_mask].astype(np.float64),
                        minlength=self.B)
        return np.concatenate([[0.0], np.cumsum(c)])

    def best_wilson(self, y_hypo, min_targets, confidence):
        """Max Wilson lower bound over all valid bands for a (possibly permuted) positive
        indicator. Used by the permutation null. Returns a float (0.0 if no valid band)."""
        lo, hi, tri = _lohi_grid(self.B)
        TPc = self._cum_counts(y_hypo)
        TP = TPc[hi + 1] - TPc[lo]
        N = self.Nc[hi + 1] - self.Nc[lo]
        valid = tri & (TP >= min_targets)
        if not valid.any():
            return 0.0
        wlb = wilson_lower_bound(TP, N, confidence)
        return float(np.max(np.where(valid, wlb, -np.inf)))


def sweep_readout(binned, y_hypo, y_path, y_benign, min_targets, confidence):
    """Find the best band for one binned readout, ranking by Wilson LB of hypo-vs-all
    precision. Returns a dict of the best band's statistics (or None if no band clears
    min_targets). ``y_*`` are 0/1 indicator arrays over the full universe.

    Reported per band:
      lo_bin, hi_bin, lo_edge, hi_edge; n_hypo/n_path/n_benign/n_total in-band;
      precision_all = TP/N (rank statistic); precision_path = TP/(TP+n_path);
      ratio = TP/(n_path+n_benign) (the raw hypo:non-hypo enrichment, inf-safe);
      wilson_lb (of precision_all).
    """
    lo, hi, tri = _lohi_grid(binned.B)
    TPc = binned._cum_counts(y_hypo)
    Pc = binned._cum_counts(y_path)
    Bnc = binned._cum_counts(y_benign)

    TP = TPc[hi + 1] - TPc[lo]
    Np = Pc[hi + 1] - Pc[lo]
    Bn = Bnc[hi + 1] - Bnc[lo]
    N = binned.Nc[hi + 1] - binned.Nc[lo]

    valid = tri & (TP >= min_targets)
    if not valid.any():
        return None

    wlb = wilson_lower_bound(TP, N, confidence)
    wlb_masked = np.where(valid, wlb, -np.inf)
    bi, bj = np.unravel_index(int(np.argmax(wlb_masked)), wlb.shape)

    tp = float(TP[bi, bj])
    npath = float(Np[bi, bj])
    nben = float(Bn[bi, bj])
    ntot = float(N[bi, bj])
    non = npath + nben
    return {
        "lo_bin": int(bi),
        "hi_bin": int(bj),
        "lo_edge": float(binned.edges[bi]),
        "hi_edge": float(binned.edges[bj + 1]),
        "n_hypo": int(tp),
        "n_path": int(npath),
        "n_benign": int(nben),
        "n_total": int(ntot),
        "precision_all": tp / ntot if ntot else 0.0,
        "precision_path": tp / (tp + npath) if (tp + npath) else 0.0,
        "ratio": (tp / non) if non else float("inf"),
        "wilson_lb": float(wlb[bi, bj]),
    }


def band_membership(binned, lo_bin, hi_bin):
    """Boolean mask of variants whose bin falls in [lo_bin, hi_bin] (excluded -> False)."""
    return binned.valid_mask & (binned.k >= lo_bin) & (binned.k <= hi_bin)
