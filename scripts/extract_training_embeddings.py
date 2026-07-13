"""STAGE 1b (GPU): ESM-C embeddings for the subsampled multi-gene training data.

Context: BRCA2 hypomorph triage. The ClinVar path/benign classifier and the five
selection-type regression probes (and their centroids) are trained on multi-gene DMS /
ClinVar data. Rather than depend on dms_contrastive's shared H5 cache (keyed by windowed
sequence hash, mixed across window sizes -> fragile hit rate), we embed a subsample fresh
with the SAME ESM-C revision and window as the BRCA2 features, guaranteeing consistency.

We only need the mut-wt DELTA (the representation the projection head consumes and the one
the BRCA2 readouts use). WT sequences are reconstructed from ProteinGym / ClinVar metadata
`target_seq`, so the huge `mutated_sequence` column is never loaded.

Output: training_embeddings.pkl consumed by build_training_artifacts.py.

Usage (dms_contrastive Singularity overlay, GPU):
    python scripts/extract_training_embeddings.py --config configs/brca2_panelC.yaml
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

from hypo.io_variants import parse_variant
from hypo import datasets as ds
from hypo.features import embeddings_gpu as eg


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def _make_records(df, seq_by_key, key_col, make_windows, window_size, hypo_exclude=None):
    """Build (variant_id, key, wt_window, mut_window, local_pos) for rows whose WT seq is
    known and whose position validates. Drops variants in hypo_exclude (by variant string)."""
    hypo_exclude = hypo_exclude or set()
    recs, n_noseq, n_mismatch, n_excl = [], 0, 0, 0
    for df_pos, (_, row) in enumerate(df.iterrows()):
        mutant = str(row["mutant"]).strip()
        if mutant in hypo_exclude:
            n_excl += 1
            continue
        key = row[key_col]
        wt_seq = seq_by_key.get(key)
        if wt_seq is None or not isinstance(wt_seq, str):
            n_noseq += 1
            continue
        parsed = parse_variant(mutant)
        if parsed is None:
            continue
        wt_aa, pos, mut_aa = parsed
        if pos > len(wt_seq) or wt_seq[pos - 1] != wt_aa:
            n_mismatch += 1
            continue
        try:
            wt_win, mut_win, lp = make_windows(wt_seq, wt_aa, pos, mut_aa, window_size)
        except ValueError:
            n_mismatch += 1
            continue
        recs.append((mutant, key, wt_win, mut_win, lp, df_pos))
    print(f"    kept {len(recs)} (dropped: {n_noseq} no-WT-seq, {n_mismatch} pos-mismatch, "
          f"{n_excl} hypomorph-excluded)")
    return recs


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_path = cfg["training_embeddings_path"]
    if os.path.exists(out_path) and not args.force:
        print(f"Output exists at {out_path}. Use --force to overwrite.")
        sys.exit(0)

    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    dc_root = cfg["dms_contrastive_root"]
    eg.add_dms_contrastive_to_path(dc_root)
    from inference.extract_pc1_embeddings import make_windows

    window_size = int(cfg.get("window_size", 1000))
    sub = cfg["subsample"]
    seed = sub.get("seed", 0)

    # Exclude only the suspected-hypomorph variants (per user: keep other BRCA2 in training).
    import pandas as pd
    hypo_exclude = set(pd.read_csv(cfg["positives_csv"])[cfg["positives_col"]]
                       .dropna().astype(str).str.strip())

    dms_seqs = ds.load_target_seqs_dms(cfg["dms_substitutions_csv"])
    uni_seqs = ds.load_target_seqs_uniprot(cfg["pb_metadata_csv"])

    # Collect all records across sources so we embed in one ESM-C pass.
    groups = {}  # name -> list of records

    src_df = {}  # group name -> its subsampled DataFrame (for positional metadata lookup)

    print("ClinVar (path/benign, multi-gene):")
    clinvar = ds.load_clinvar(cfg["clinvar_csv"], light=True)
    clinvar = ds.subsample_rows(clinvar, sub["clinvar_max"], seed)
    groups["clinvar"] = _make_records(clinvar, uni_seqs, "uniprot_id", make_windows,
                                      window_size, hypo_exclude=hypo_exclude)
    src_df["clinvar"] = clinvar

    for stype, path in cfg["selection_type_csvs"].items():
        print(f"Selection type '{stype}':")
        df = ds.load_selection_type(path, light=True)
        df = ds.subsample_per_group(df, "dms_id", sub["per_gene_regression"], seed,
                                    total_max=sub.get("selection_type_max"))
        groups[stype] = _make_records(df, dms_seqs, "dms_id", make_windows, window_size,
                                      hypo_exclude=hypo_exclude)
        src_df[stype] = df

    # Flatten for one embedding pass.
    flat = [(name, i, r) for name, recs in groups.items() for i, r in enumerate(recs)]
    all_wt = [r[2] for _, _, r in flat]
    all_mut = [r[3] for _, _, r in flat]
    print(f"\nTotal training windows to embed: {len(flat)} variants x2 (mut+wt)")

    print("\nLoading ESM-C...")
    model, tok, kind = eg.load_model("esmc", cfg.get("model_cache"), device, dc_root)
    batch_size = int(cfg.get("batch_size", 16))
    wt_emb = eg.embed_meanpool(all_wt, model, tok, kind, device, batch_size, dc_root)
    mut_emb = eg.embed_meanpool(all_mut, model, tok, kind, device, batch_size, dc_root)
    delta = (mut_emb - wt_emb).astype(np.float32)
    print(f"delta: {delta.shape}")

    # Re-split deltas by source group (flat is in group order), pulling per-row metadata
    # positionally from the source DataFrame via the stored df_pos index.
    out = {"window_size": window_size, "esm_dim": delta.shape[1]}
    idx = 0
    out_groups = {}
    for name, recs in groups.items():
        n = len(recs)
        d = delta[idx: idx + n]
        idx += n
        df = src_df[name]
        variant_ids = [r[0] for r in recs]
        keys = [r[1] for r in recs]
        df_pos = [r[5] for r in recs]
        entry = {"variant_id": np.array(variant_ids), "key": np.array(keys), "delta": d}
        if name == "clinvar":
            entry["label"] = df["DMS_score_bin"].to_numpy()[df_pos].astype(int)
        else:
            entry["score"] = df["DMS_score"].to_numpy()[df_pos].astype(float)
            entry["bin"] = df["DMS_score_bin"].to_numpy()[df_pos]
            entry["dms_id"] = df["dms_id"].to_numpy()[df_pos]
        out_groups[name] = entry
        print(f"  {name}: {n} variants, delta={d.shape}")
    out["groups"] = out_groups

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(out, f)
    print(f"\nSaved training embeddings to {out_path}")


if __name__ == "__main__":
    main()
