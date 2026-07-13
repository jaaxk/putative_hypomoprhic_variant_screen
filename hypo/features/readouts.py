"""Assemble the full 1-D readout matrix over the analysis universe.

Context: BRCA2 hypomorph triage. Given the GPU features (BRCA2 embeddings/LLR/projection)
and the fitted artifacts (classifiers/regressors/centroids), this builds one column per
readout for every universe variant, tagged with a `family` (used for the per-family
permutation null and de-correlated corroboration) and a `space`. Readout families:

  rawdim_<model> : each dimension of the mut-wt delta (esmc/esm2/esm1b)
  projdim        : each dimension of the 256-d projection
  classifier     : decision score of each fitted classifier (ESM-C delta + projection)
  regressor      : predicted value of each fitted regression probe
  distance       : cosine/euclid to each hi & lo centroid, hi->lo axis score, and
                   distance-to-WT (||delta|| per model; cos/euclid to WT in projection)
  llr            : ESM masked-marginal LLR per model
  alphamissense  : AlphaMissense pathogenicity score

OF-derived readouts are tagged of_sensitive=True (the OF assay only covers part of the
panel-C position range; those readouts are extrapolated outside it).
"""

from dataclasses import dataclass

import numpy as np

from hypo.features import probes, centroids as C


@dataclass
class ScreenData:
    variant_id: np.ndarray
    cls: np.ndarray          # {"hypo","path","benign"}
    position: np.ndarray
    is_anchor: np.ndarray
    values: np.ndarray       # (N, R)
    meta: list               # list of dicts: {name, family, space, of_sensitive}

    def y(self, cls_name):
        return (self.cls == cls_name).astype(np.float64)


_SPACE_TO_KEY = {"esmc_delta": "esmc", "esm2_delta": "esm2", "esm1b_delta": "esm1b"}


def build(F, artifacts, cls, cfg, am_scores=None):
    """F: GPU features dict. artifacts: fitted models/centroids. cls: class per F-variant.
    am_scores: optional {variant->AlphaMissense score}. Returns ScreenData over the universe."""
    in_uni = F["in_universe"]
    vid = F["variant_id"][in_uni]
    position = F["position"][in_uni]
    cls_u = cls[in_uni]
    anchor = cfg.get("anchor_id", "")
    is_anchor = vid == anchor
    esm_models = list(F["esm_models"])

    # Representations over the universe subset.
    reps = {}
    for m in esm_models:
        reps[f"{m}_delta"] = (F[f"{m}_mut"][in_uni] - F[f"{m}_wt"][in_uni]).astype(np.float64)
    reps["proj"] = F["proj"][in_uni].astype(np.float64)

    columns, meta = [], []

    def add(name, family, space, values, of_sensitive=False):
        columns.append(np.asarray(values, dtype=np.float64))
        meta.append({"name": name, "family": family, "space": space,
                     "of_sensitive": of_sensitive})

    # --- raw embedding dims (delta) + projection dims ---
    for m in esm_models:
        X = reps[f"{m}_delta"]
        for d in range(X.shape[1]):
            add(f"{m}_dim{d}", f"rawdim_{m}", f"{m}_delta", X[:, d])
    Xp = reps["proj"]
    for d in range(Xp.shape[1]):
        add(f"proj_dim{d}", "projdim", "proj", Xp[:, d])

    # --- classifiers (decision score) ---
    for name, clf in artifacts["classifiers"].items():
        target, space = name.split("__")
        X = reps[space]
        add(f"clf_{name}", "classifier", space, probes.classifier_score(clf, X),
            of_sensitive=target == "of")

    # --- regression probes (prediction) ---
    for name, reg in artifacts["regressors"].items():
        target, space = name.split("__")  # e.g. reg_of, reg_Stability
        X = reps[space]
        add(f"{name}", "regressor", space, probes.regressor_predict(reg, X),
            of_sensitive=target == "reg_of")

    # --- distances to centroids (cos/euclid to hi & lo, hi->lo axis) ---
    for name, (hi, lo) in artifacts["centroids"].items():
        target, space = name.split("__")
        X = reps[space]
        of_sens = target in ("of",)
        add(f"cos_hi_{name}", "distance", space, C.cosine_dist(X, hi), of_sens)
        add(f"cos_lo_{name}", "distance", space, C.cosine_dist(X, lo), of_sens)
        add(f"euc_hi_{name}", "distance", space, C.euclid_dist(X, hi), of_sens)
        add(f"euc_lo_{name}", "distance", space, C.euclid_dist(X, lo), of_sens)
        add(f"axis_{name}", "distance", space, C.axis_score(X, hi, lo), of_sens)

    # --- distance-to-WT ---
    for m in esm_models:
        add(f"delta_mag_{m}", "distance", f"{m}_delta", C.delta_magnitude(reps[f"{m}_delta"]))
    if "wt_proj" in F:
        wtp = F["wt_proj"].astype(np.float64)
        add("proj_wtdist_cos", "distance", "proj", C.cosine_dist(Xp, wtp))
        add("proj_wtdist_euc", "distance", "proj", C.euclid_dist(Xp, wtp))

    # --- ESM LLR ---
    for m in esm_models:
        add(f"llr_{m}", "llr", f"{m}_llr", F[f"{m}_llr"][in_uni])

    # --- AlphaMissense ---
    if am_scores:
        am = np.array([am_scores.get(v, np.nan) for v in vid], dtype=np.float64)
        n_missing = int(np.isnan(am).sum())
        print(f"  AlphaMissense: {len(am) - n_missing}/{len(am)} universe variants matched")
        add("alphamissense", "alphamissense", "score", am)

    values = np.column_stack(columns)
    print(f"Assembled {values.shape[1]} readouts over {values.shape[0]} universe variants "
          f"(families: {sorted(set(m['family'] for m in meta))})")
    return ScreenData(variant_id=vid, cls=cls_u, position=position, is_anchor=is_anchor,
                      values=values, meta=meta)
