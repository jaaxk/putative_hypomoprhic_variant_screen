"""Run the full purity screen from a YAML config.

Usage:
    python scripts/run_purity_screen.py --config configs/brca2_panelC.yaml
"""

import argparse
import os
import sys

import yaml

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from src.data import load_embeddings
from src.purity import screen_all_dimensions
from src.validate import validate_rules
from src.rules import call_variants
from src.report import write_rules_table, write_variant_calls, plot_top_rules, write_report_md


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Path to a YAML config (see configs/).")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    name = cfg.get("name", os.path.splitext(os.path.basename(args.config))[0])
    print(f"=== Purity screen: {name} ===")
    dataset = load_embeddings(cfg["embeddings_path"])

    min_support = cfg.get("min_support", 20)
    confidence = cfg.get("confidence", 0.95)
    alpha = cfg.get("alpha", 0.05)
    seed = cfg.get("seed", 0)

    print("\n--- Screening all dimensions ---")
    rules = screen_all_dimensions(dataset.spaces, dataset.label,
                                   min_support=min_support, confidence=confidence)
    for r in rules:
        r["rule_id"] = f"{r['space']}_{r['dim']}_{r['direction']}"
    print(f"{len(rules)} candidate rules clear min_support={min_support}")

    print("\n--- Validating candidate rules (split-half + permutation) ---")
    rules = validate_rules(
        dataset, rules,
        min_support=min_support, confidence=confidence,
        n_permutations=cfg.get("n_permutations", 500),
        n_split_half_seeds=cfg.get("n_split_half_seeds", 10),
        split_half_support_frac=cfg.get("split_half_support_frac", 0.5),
        split_half_precision_floor_frac=cfg.get("split_half_precision_floor_frac", 0.8),
        alpha=alpha, seed=seed,
    )
    n_validated = sum(1 for r in rules if r["validated"])
    print(f"{n_validated} / {len(rules)} candidate rules validated (alpha={alpha})")

    print("\n--- Calling variants ---")
    calls_df = call_variants(
        dataset, [r for r in rules if r["validated"]],
        min_rules_for_confirmed=cfg.get("min_rules_for_confirmed", 2),
    )
    print(calls_df["final_call"].value_counts().to_string())

    output_dir = cfg.get("output_dir", os.path.join("results", name))
    os.makedirs(output_dir, exist_ok=True)
    write_rules_table(rules, os.path.join(output_dir, "pure_rules_ranked.csv"))
    write_variant_calls(calls_df, os.path.join(output_dir, "variant_calls.csv"))
    plot_top_rules(dataset, rules, os.path.join(output_dir, "plots"), top_k=cfg.get("n_plots", 10))
    write_report_md(rules, calls_df, os.path.join(output_dir, "report.md"),
                     {**cfg, "name": name, "min_support": min_support, "alpha": alpha})
    print(f"\nDone. Outputs in {output_dir}")


if __name__ == "__main__":
    main()
