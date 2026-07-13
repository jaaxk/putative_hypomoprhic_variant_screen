"""Centroids, distances, and hi->lo axis scores in an arbitrary embedding space.

Used both to build class centroids from training/labelled embeddings (stage 2a) and to
turn a fitted centroid into per-variant 1-D readouts (stage 2b). All functions operate on
a 2-D array X (N, D) of variant embeddings in whatever space the centroid lives in
(ESM delta, projection, or a model-specific delta) -- the caller keeps spaces consistent.
"""

import numpy as np


def centroid(X):
    return np.asarray(X, dtype=np.float64).mean(axis=0)


def build_hi_lo(X, is_hi, is_lo):
    """Return (hi_centroid, lo_centroid) from boolean masks over rows of X."""
    return centroid(X[is_hi]), centroid(X[is_lo])


def euclid_dist(X, c):
    return np.linalg.norm(np.asarray(X, dtype=np.float64) - np.asarray(c), axis=1)


def cosine_dist(X, c):
    X = np.asarray(X, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    xn = np.linalg.norm(X, axis=1)
    cn = np.linalg.norm(c)
    denom = xn * cn
    sim = np.where(denom > 0, (X @ c) / np.where(denom > 0, denom, 1.0), 0.0)
    return 1.0 - sim


def axis_score(X, hi, lo):
    """Signed position of each variant along the lo->hi axis: 0 at lo, 1 at hi.
    ((x - lo) . (hi - lo)) / |hi - lo|^2. Degenerate (hi==lo) -> zeros."""
    hi = np.asarray(hi, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    u = hi - lo
    denom = float(u @ u)
    if denom <= 0:
        return np.zeros(len(X))
    return (np.asarray(X, dtype=np.float64) - lo) @ u / denom


def delta_magnitude(delta):
    """||mut - wt|| -- the perturbation magnitude (euclidean distance to WT in delta space,
    where WT is the zero vector). A well-defined stand-in for 'distance from WT'."""
    return np.linalg.norm(np.asarray(delta, dtype=np.float64), axis=1)
