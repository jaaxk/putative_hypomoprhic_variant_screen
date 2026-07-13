"""STAGE 2a (CPU): fit the readout models (classifiers, regression probes, centroids).

Context: BRCA2 hypomorph triage. Consumes the GPU outputs (features_gpu.pkl = BRCA2
universe + OF-assay embeddings; training_embeddings.pkl = subsampled multi-gene ESM-C
deltas) and fits every model whose output becomes a 1-D readout:

  classifiers (decision score):  ClinVar path/benign (multi-gene), BRCA2-OF hi/lo
                                 quartile, Sounak BRCA2 path/benign
  regression probes (prediction): BRCA2-OF, and 5 selection types (multi-gene, per-assay
                                 z-scored so scales are comparable)
  centroids (hi/lo, + axis):     OF-BRCA2, Sounak-BRCA2 (ESM-C delta + projection AND
                                 ESM2/ESM-1b delta), 5 selection types + ClinVar (ESM-C)

All ESM-C readouts are fit over BOTH the raw ESM-C delta and the 256-d projection
(projection = the trained head applied to the delta -- computed here on CPU). Only the
135 suspected hypomorphs are excluded from any training set (per user).

Output: artifacts.pkl consumed by run_hypomorph_screen.py.

Usage (dms_contrastive Singularity overlay, CPU):
    python scripts/build_training_artifacts.py --config configs/brca2_panelC.yaml
"""

import argparse
import os
import pickle
import sys

import numpy as np
import torch
import yaml

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from hypo.io_variants import load_universe
from hypo.datasets import load_of_brca2
from hypo.features import embeddings_gpu as eg
from hypo.features import probes, centroids as C


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_path = cfg["artifacts_path"]
    if os.path.exists(out_path) and not args.force:
        print(f"Output exists at {out_path}. Use --force to overwrite.")
        sys.exit(0)

    device = torch.device("cpu")
    dc_root = cfg["dms_contrastive_root"]

    # --- Load GPU features (BRCA2) ---
    with open(cfg["gpu_features_path"], "rb") as f:
        F = pickle.load(f)
    vid = F["variant_id"]
    esm_models = list(F["esm_models"])
    in_uni = F["in_universe"]
    in_of = F["in_of"]

    def delta(model):
        return (F[f"{model}_mut"] - F[f"{model}_wt"]).astype(np.float64)

    esmc_delta = delta("esmc")
    proj = F["proj"].astype(np.float64)
    print(f"BRCA2 features: {len(vid)} variants, esmc_delta={esmc_delta.shape}, proj={proj.shape}")

    # class labels for the universe
    uni = load_universe(cfg["positives_csv"], cfg["positives_col"], cfg["three_class_csv"],
                        cfg["class_cols"], cfg["gene"], cfg.get("anchor_id", ""))
    cls_by_v = dict(zip(uni.variant_id, uni.cls))
    cls = np.array([cls_by_v.get(v, "none") for v in vid])

    # OF scores for OF-assay variants
    of_df = load_of_brca2(cfg["of_csv"], cfg["of_dms_id"])
    of_score_by_v = dict(zip(of_df["mutant"].astype(str).str.strip(), of_df["DMS_score"]))

    # --- Load training embeddings (multi-gene) + project on CPU ---
    with open(cfg["training_embeddings_path"], "rb") as f:
        T = pickle.load(f)
    net, proj_dim = eg.load_projection_head(cfg["projection_run_dir"],
                                            esm_dim=esmc_delta.shape[1], device=device,
                                            dms_contrastive_root=dc_root)

    def proj_of_delta(d):
        d = np.asarray(d, dtype=np.float32)
        return eg.project(net, d, np.zeros_like(d), device).astype(np.float64)

    artifacts = {"classifiers": {}, "regressors": {}, "centroids": {},
                 "esm_models": esm_models, "proj_dim": int(proj_dim), "meta": {}}
    seed = cfg["subsample"].get("seed", 0)

    def add_classifier(name, X, y):
        artifacts["classifiers"][name] = probes.fit_classifier(X, y, seed=seed)
        print(f"  classifier {name}: n={len(y)} pos_rate={np.mean(y):.3f}")

    def add_regressor(name, X, y):
        m = np.isfinite(y)
        artifacts["regressors"][name] = probes.fit_regressor(X[m], y[m])
        print(f"  regressor {name}: n={int(m.sum())}")

    def add_centroid(name, X, is_hi, is_lo):
        artifacts["centroids"][name] = C.build_hi_lo(X, is_hi, is_lo)
        print(f"  centroid {name}: n_hi={int(is_hi.sum())} n_lo={int(is_lo.sum())}")

    # ===== ClinVar path/benign classifier + centroid (multi-gene, ESM-C) =====
    clin = T["groups"]["clinvar"]
    clin_proj = proj_of_delta(clin["delta"])
    y = clin["label"].astype(int)
    print("ClinVar:")
    add_classifier("clinvar__esmc_delta", clin["delta"], y)
    add_classifier("clinvar__proj", clin_proj, y)
    add_centroid("clinvar__esmc_delta", clin["delta"], y == 1, y == 0)
    add_centroid("clinvar__proj", clin_proj, y == 1, y == 0)

    # ===== 5 selection-type regression probes + hi/lo centroids (multi-gene, ESM-C) =====
    for stype in cfg["selection_type_csvs"]:
        g = T["groups"][stype]
        gproj = proj_of_delta(g["delta"])
        yz = probes.zscore_by_group(g["score"], g["dms_id"])   # per-assay z-scored target
        b = np.asarray(g["bin"])
        hi = b == 1
        lo = b == 0
        print(f"Selection '{stype}':")
        add_regressor(f"reg_{stype}__esmc_delta", g["delta"], yz)
        add_regressor(f"reg_{stype}__proj", gproj, yz)
        add_centroid(f"sel_{stype}__esmc_delta", g["delta"], hi, lo)
        add_centroid(f"sel_{stype}__proj", gproj, hi, lo)

    # ===== BRCA2 OrganismalFitness (hi/lo quartile classifier + regression + centroids) =====
    has_of_score = np.array([v in of_score_by_v for v in vid])
    of_mask = in_of & has_of_score
    of_scores = np.array([of_score_by_v[v] for v in vid[of_mask]], dtype=float)
    q25, q75 = np.quantile(of_scores, [0.25, 0.75])
    of_hi = of_scores >= q75
    of_lo = of_scores <= q25
    print(f"OF-BRCA2: {int(of_mask.sum())} scored variants; q25={q25:.3f} q75={q75:.3f}")
    Xd, Xp = esmc_delta[of_mask], proj[of_mask]
    qsel = of_hi | of_lo
    add_classifier("of__esmc_delta", Xd[qsel], of_hi[qsel].astype(int))
    add_classifier("of__proj", Xp[qsel], of_hi[qsel].astype(int))
    add_regressor("reg_of__esmc_delta", Xd, of_scores)
    add_regressor("reg_of__proj", Xp, of_scores)
    add_centroid("of__esmc_delta", Xd, of_hi, of_lo)
    add_centroid("of__proj", Xp, of_hi, of_lo)
    for m in esm_models:
        if m != "esmc":
            add_centroid(f"of__{m}_delta", delta(m)[of_mask], of_hi, of_lo)

    # ===== Sounak BRCA2 path/benign classifier + centroids (benign=hi, path=lo) =====
    pb_mask = in_uni & ((cls == "path") | (cls == "benign"))
    yb = (cls[pb_mask] == "benign").astype(int)
    print(f"Sounak path/benign: {int(pb_mask.sum())} variants, benign_rate={yb.mean():.3f}")
    Xd, Xp = esmc_delta[pb_mask], proj[pb_mask]
    add_classifier("sounak__esmc_delta", Xd, yb)
    add_classifier("sounak__proj", Xp, yb)
    add_centroid("sounak__esmc_delta", Xd, yb == 1, yb == 0)
    add_centroid("sounak__proj", Xp, yb == 1, yb == 0)
    for m in esm_models:
        if m != "esmc":
            add_centroid(f"sounak__{m}_delta", delta(m)[pb_mask], yb == 1, yb == 0)

    # OF assay domain (position range) -> flag OF readouts as extrapolated outside it.
    of_positions = F["position"][in_of]
    artifacts["of_domain"] = (int(of_positions.min()), int(of_positions.max()))
    artifacts["meta"] = {
        "n_brca2": int(len(vid)),
        "n_clinvar": int(len(y)),
        "of_domain": artifacts["of_domain"],
        "selection_types": list(cfg["selection_type_csvs"].keys()),
    }
    print(f"OF domain (positions): {artifacts['of_domain']}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(artifacts, f)
    print(f"\nSaved artifacts: {len(artifacts['classifiers'])} classifiers, "
          f"{len(artifacts['regressors'])} regressors, {len(artifacts['centroids'])} centroids "
          f"-> {out_path}")


if __name__ == "__main__":
    main()
