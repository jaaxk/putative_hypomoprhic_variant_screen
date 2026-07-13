"""STAGE 1 (GPU): extract ESM embeddings + LLR + projection for the BRCA2 feature set.

Context: BRCA2 hypomorph triage. This is the only GPU step. It embeds every variant we
will screen or use to build a BRCA2-intrinsic centroid -- the 3-class analysis universe
(hypo/path/benign) plus the BRCA2 OrganismalFitness (Erwood) assay variants -- with each
requested ESM model (ESM-C, ESM2, ESM-1b), storing the mut-window and wt-window
mean-pooled embeddings (so downstream can form both the mut-wt delta and raw mut-space
distances), the masked-marginal LLR, and the ESM-C contrastive projection.

Multi-gene training data (ClinVar, the 5 selection types) is NOT embedded here -- the CPU
stage reuses dms_contrastive's cached ESM-C embeddings for those. Output is a single
pickle keyed by variant_id, consumed by build_training_artifacts.py + run_hypomorph_screen.py.

Usage (inside the dms_contrastive Singularity overlay, GPU):
    python scripts/extract_variant_features.py --config configs/brca2_panelC.yaml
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

from hypo.io_variants import load_universe, parse_variant
from hypo.datasets import load_of_brca2
from hypo.features import embeddings_gpu as eg


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true", help="overwrite existing output")
    p.add_argument("--limit", type=int, default=0,
                   help="if >0, only process the first N variants (smoke test)")
    return p.parse_args()


def build_feature_set(cfg):
    """Return parallel lists (variant_id, wt_aa, pos, mut_aa, in_universe, in_of) for the
    union of the analysis universe and the BRCA2 OF-assay variants."""
    uni = load_universe(
        positives_csv=cfg["positives_csv"], positives_col=cfg["positives_col"],
        three_class_csv=cfg["three_class_csv"], class_cols=cfg["class_cols"],
        gene=cfg["gene"], anchor_id=cfg.get("anchor_id", ""),
    )
    uni_set = set(uni.variant_id.tolist())

    of_df = load_of_brca2(cfg["of_csv"], cfg["of_dms_id"])
    of_variants = [str(v).strip() for v in of_df["mutant"]]
    of_set = set(of_variants)

    all_ids = sorted(uni_set | of_set)
    records = []
    skipped = []
    for vid in all_ids:
        parsed = parse_variant(vid)
        if parsed is None:
            skipped.append(vid)
            continue
        wt_aa, pos, mut_aa = parsed
        records.append((vid, wt_aa, pos, mut_aa, vid in uni_set, vid in of_set))
    if skipped:
        print(f"  Skipped {len(skipped)} unparseable feature-set variants: {skipped[:5]}...")
    print(f"Feature set: {len(records)} variants "
          f"({len(uni_set)} universe, {len(of_set)} OF, "
          f"{len(uni_set & of_set)} in both)")
    return records


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_path = cfg["gpu_features_path"]
    if os.path.exists(out_path) and not args.force:
        print(f"Output exists at {out_path}. Use --force to overwrite.")
        sys.exit(0)

    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    dc_root = cfg["dms_contrastive_root"]
    eg.add_dms_contrastive_to_path(dc_root)
    from inference.extract_pc1_embeddings import load_fasta, make_windows

    wt_seq = load_fasta(cfg["fasta"])
    print(f"WT sequence: {len(wt_seq)} aa")

    records = build_feature_set(cfg)
    if args.limit:
        records = records[:args.limit]
        print(f"LIMIT: processing only {len(records)} variants (smoke test)")

    window_size = int(cfg.get("window_size", 1000))
    variant_ids, wt_aas, positions, mut_aas, in_uni, in_of = [], [], [], [], [], []
    wt_windows, mut_windows, local_positions = [], [], []
    mismatches = []
    for vid, wt_aa, pos, mut_aa, u, o in records:
        try:
            wt_win, mut_win, lp = make_windows(wt_seq, wt_aa, pos, mut_aa, window_size)
        except ValueError as e:
            mismatches.append((vid, str(e)))
            continue
        variant_ids.append(vid); wt_aas.append(wt_aa); positions.append(pos)
        mut_aas.append(mut_aa); in_uni.append(u); in_of.append(o)
        wt_windows.append(wt_win); mut_windows.append(mut_win); local_positions.append(lp)
    if mismatches:
        print(f"  WARNING: {len(mismatches)} variants failed windowing/WT-check: {mismatches[:5]}")
    n = len(variant_ids)
    print(f"Windowed {n} variants (window_size={window_size}); "
          f"window lengths min={min(len(w) for w in wt_windows)} max={max(len(w) for w in wt_windows)}")

    out = {
        "variant_id": np.array(variant_ids),
        "wt_aa": np.array(wt_aas),
        "position": np.array(positions, dtype=int),
        "mut_aa": np.array(mut_aas),
        "in_universe": np.array(in_uni, dtype=bool),
        "in_of": np.array(in_of, dtype=bool),
        "window_size": window_size,
        "gene": cfg["gene"],
        "of_dms_id": cfg["of_dms_id"],
        "esm_models": list(cfg["esm_models"]),
        "projection_run_dir": cfg["projection_run_dir"],
    }

    cache_dir = cfg.get("model_cache")
    batch_size = int(cfg.get("batch_size", 16))
    esmc_mut = esmc_wt = None
    for model_key in cfg["esm_models"]:
        print(f"\n=== {model_key} ===")
        model, tok, kind = eg.load_model(model_key, cache_dir, device, dc_root)
        mut_emb = eg.embed_meanpool(mut_windows, model, tok, kind, device, batch_size, dc_root)
        wt_emb = eg.embed_meanpool(wt_windows, model, tok, kind, device, batch_size, dc_root)
        llr = eg.compute_llr(wt_windows, mut_aas, local_positions, model, tok, kind,
                             device, batch_size, dc_root)
        out[f"{model_key}_mut"] = mut_emb.astype(np.float32)
        out[f"{model_key}_wt"] = wt_emb.astype(np.float32)
        out[f"{model_key}_llr"] = llr.astype(np.float32)
        print(f"  {model_key}: mut={mut_emb.shape} wt={wt_emb.shape} "
              f"llr[min={llr.min():.3f} max={llr.max():.3f} mean={llr.mean():.3f}]")
        if model_key == "esmc":
            esmc_mut, esmc_wt = mut_emb, wt_emb
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ESM-C contrastive projection (delta -> P dims). WT reference = project(0-delta), a
    # single constant point (normalize_to_wt subtracts wt inside the head).
    if "esmc" in cfg["esm_models"]:
        print("\n=== projection head (ESM-C) ===")
        net, proj_dim = eg.load_projection_head(
            cfg["projection_run_dir"], esm_dim=esmc_mut.shape[1], device=device,
            dms_contrastive_root=dc_root)
        out["proj"] = eg.project(net, esmc_mut, esmc_wt, device).astype(np.float32)
        out["wt_proj"] = eg.project(net, esmc_wt[:1], esmc_wt[:1], device)[0].astype(np.float32)
        print(f"  proj={out['proj'].shape}, wt_proj={out['wt_proj'].shape}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(out, f)
    anchor = cfg.get("anchor_id", "")
    print(f"\nSaved {n} variants to {out_path}")
    print(f"  anchor '{anchor}' present: {anchor in set(variant_ids)}")


if __name__ == "__main__":
    main()
