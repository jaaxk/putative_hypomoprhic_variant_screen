"""STAGE 2b (CPU): the band-purity screen, significance, plots, and corroboration.

Context: BRCA2 hypomorph triage. Assembles the readout matrix (from GPU features +
fitted artifacts), sweeps a quantile-binned two-sided band per readout, attaches an
advisory per-family permutation p-value / FDR, renders the top jitter plots, and scores
each hypomorph by corroboration to produce a shortlist.

Usage (dms_contrastive Singularity overlay, CPU):
    python scripts/run_hypomorph_screen.py --config configs/brca2_panelC.yaml
"""

import argparse
import os
import pickle
import sys

import numpy as np
import yaml

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from hypo.io_variants import load_universe
from hypo.datasets import load_alphamissense
from hypo.features import readouts as R
from hypo.bands import BinnedReadout, sweep_readout, band_membership
from hypo.stats import permutation_null_by_family, assign_significance
from hypo import report, corroborate


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    with open(cfg["gpu_features_path"], "rb") as f:
        F = pickle.load(f)
    with open(cfg["artifacts_path"], "rb") as f:
        artifacts = pickle.load(f)

    uni = load_universe(cfg["positives_csv"], cfg["positives_col"], cfg["three_class_csv"],
                        cfg["class_cols"], cfg["gene"], cfg.get("anchor_id", ""))
    cls_by_v = dict(zip(uni.variant_id, uni.cls))
    cls = np.array([cls_by_v.get(v, "none") for v in F["variant_id"]])

    am_scores = None
    am_path = cfg.get("alphamissense_path")
    if am_path and os.path.exists(am_path):
        am_scores = load_alphamissense(am_path)

    sd = R.build(F, artifacts, cls, cfg, am_scores=am_scores)

    n_bins = int(cfg.get("n_bins", 100))
    min_targets = int(cfg.get("min_targets", 5))
    confidence = float(cfg.get("confidence", 0.95))
    seed = int(cfg.get("seed", 0))

    y_hypo, y_path, y_benign = sd.y("hypo"), sd.y("path"), sd.y("benign")
    print(f"\nScreening {sd.values.shape[1]} readouts x ~{n_bins}-bin bands "
          f"(min_targets={min_targets}); universe hypo={int(y_hypo.sum())} "
          f"path={int(y_path.sum())} benign={int(y_benign.sum())}")

    from tqdm import tqdm
    records, binned_list, families = [], [], []
    for col in tqdm(range(sd.values.shape[1]), desc="band sweep", unit="readout"):
        m = sd.meta[col]
        b = BinnedReadout.build(sd.values[:, col], n_bins)
        binned_list.append(b)
        families.append(m["family"])
        rec = {"col": col, "name": m["name"], "family": m["family"], "space": m["space"],
               "of_sensitive": m["of_sensitive"], "wilson_lb": None, "membership": None,
               "anchor_in_band": False}
        if b is not None:
            res = sweep_readout(b, y_hypo, y_path, y_benign, min_targets, confidence)
            if res is not None:
                membership = band_membership(b, res["lo_bin"], res["hi_bin"])
                rec.update(res)
                rec["membership"] = membership
                rec["anchor_in_band"] = bool(membership[sd.is_anchor].any())
        records.append(rec)

    n_band = sum(1 for r in records if r["membership"] is not None)
    print(f"{n_band}/{len(records)} readouts produced a band clearing min_targets")

    print("\nPermutation null (per family, advisory)...")
    null = permutation_null_by_family(binned_list, families, y_hypo, min_targets, confidence,
                                      n_permutations=int(cfg.get("n_permutations", 200)),
                                      seed=seed)
    assign_significance(records, null)

    out_dir = cfg.get("output_dir", os.path.join("results", cfg.get("name", "screen")))
    os.makedirs(out_dir, exist_ok=True)
    ranked_df = report.write_ranked_table(records, os.path.join(out_dir, "ranked_readouts.csv"))
    report.plot_top_readouts(sd, records, os.path.join(out_dir, "plots"),
                             top_k=int(cfg.get("n_top_plots", 20)), seed=seed)

    per_variant, shortlist = corroborate.compute(sd, records,
                                                 top_k=int(cfg.get("corroboration_top_k", 20)))
    per_variant.to_csv(os.path.join(out_dir, "variant_corroboration.csv"), index=False)
    shortlist.to_csv(os.path.join(out_dir, "hypomorph_shortlist.csv"), index=False)
    print(f"Wrote corroboration ({len(shortlist)} hypomorphs) to {out_dir}")

    meta = {"n_brca2": int(len(F["variant_id"])), "of_domain": artifacts.get("of_domain"),
            "esm_models": F["esm_models"]}
    report.write_report_md(records, ranked_df, shortlist, cfg, meta,
                           os.path.join(out_dir, "report.md"))

    # anchor sanity line
    anchor_row = shortlist[shortlist["is_anchor"]]
    if len(anchor_row):
        ar = anchor_row.iloc[0]
        print(f"\nAnchor {ar['variant_id']}: family_vote={ar['family_vote']} "
              f"topk_hits={ar['topk_hits']} families=[{ar['families']}]")
    print(f"\nDone. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
