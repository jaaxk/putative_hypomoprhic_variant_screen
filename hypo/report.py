"""Output tables, markdown summary, and per-rule distribution plots."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_RULE_COLS = ["rule_id", "space", "dim", "direction", "threshold", "tp", "fp",
              "precision", "wilson_lb", "replicated", "perm_p", "validated"]


def write_rules_table(rules, path):
    df = pd.DataFrame(rules)
    cols = [c for c in _RULE_COLS if c in df.columns]
    df = df[cols].sort_values(["validated", "wilson_lb"], ascending=[False, False])
    df.to_csv(path, index=False)
    print(f"Wrote {path} ({len(df)} rules)")
    return df


def write_variant_calls(calls_df, path):
    calls_df.to_csv(path, index=False)
    print(f"Wrote {path} ({len(calls_df)} variants)")


def plot_top_rules(dataset, rules, output_dir, top_k=10):
    os.makedirs(output_dir, exist_ok=True)
    validated = sorted((r for r in rules if r.get("validated")), key=lambda r: -r["wilson_lb"])[:top_k]
    for r in validated:
        vals = dataset.spaces[r["space"]][:, r["dim"]]
        pos = vals[dataset.label == 1]
        neg = vals[dataset.label == 0]
        bins = np.histogram_bin_edges(vals, bins=40)

        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(neg, bins=bins, alpha=0.5, density=True, color="#888888",
                label=f"background (n={len(neg)})")
        ax.hist(pos, bins=bins, alpha=0.6, density=True, color="#d62728",
                label=f"suspected positive (n={len(pos)})")
        ax.axvline(r["threshold"], color="black", linestyle="--", linewidth=1,
                   label=f"threshold ({r['direction']})")
        ax.set_title(f"{r['rule_id']}  precision={r['precision']:.2f}  TP={r['tp']}  "
                     f"wilson_lb={r['wilson_lb']:.2f}  perm_p={r.get('perm_p', float('nan')):.4f}",
                     fontsize=9)
        ax.set_xlabel(f"{r['space']} dim {r['dim']}")
        ax.set_ylabel("density")
        ax.legend(fontsize=7)
        fig.tight_layout()
        out_path = os.path.join(output_dir, f"{r['rule_id']}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    print(f"Wrote {len(validated)} plot(s) to {output_dir}")


def write_report_md(rules, calls_df, path, config):
    validated = [r for r in rules if r.get("validated")]
    n_confirmed = int((calls_df["final_call"] == "confirmed").sum())
    n_discard = int((calls_df["final_call"] == "discard").sum())
    n_bg_hits = int(((calls_df["final_call"] == "background")
                      & (calls_df["n_distinct_rules_satisfied"] > 0)).sum())

    lines = [
        f"# Purity screen report: {config.get('name', '')}",
        "",
        f"- Candidate rules screened (cleared min_support={config.get('min_support')}): {len(rules)}",
        f"- Validated rules (split-half replicated + permutation p < {config.get('alpha', 0.05)}): {len(validated)}",
        f"- Suspected positives confirmed (>= {config.get('min_rules_for_confirmed')} "
        f"distinct-dimension validated rules): {n_confirmed}",
        f"- Suspected positives discarded/ambiguous: {n_discard}",
        f"- Background variants incidentally hit by >=1 validated rule "
        f"(false-positive sanity check -- should be small): {n_bg_hits}",
        "",
        "## Top validated rules",
        "",
        "| rule_id | space | dim | direction | threshold | TP | FP | precision | wilson_lb | perm_p |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(validated, key=lambda r: -r["wilson_lb"])[:20]:
        lines.append(
            f"| {r['rule_id']} | {r['space']} | {r['dim']} | {r['direction']} | "
            f"{r['threshold']:.4f} | {r['tp']} | {r['fp']} | {r['precision']:.3f} | "
            f"{r['wilson_lb']:.3f} | {r['perm_p']:.4f} |"
        )
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {path}")
