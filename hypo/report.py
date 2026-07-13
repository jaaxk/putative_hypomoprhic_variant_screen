"""Outputs for the hypomorph band-purity screen: ranked table, jitter plots, markdown.

Context: BRCA2 hypomorph triage. The headline visual is a 1-D jitter plot per top readout:
every universe variant is a point at its readout value with random y-jitter, coloured by
class (hypo=yellow, pathogenic=red, benign=green); the confirmed anchor (Y3035S) is drawn
on top in black; the best pure band is shaded.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASS_COLORS = {"hypo": "#FFC20A", "path": "#D81B60", "benign": "#1E88E5"}
CLASS_LABEL = {"hypo": "hypomorph", "path": "pathogenic", "benign": "benign"}

_TABLE_COLS = ["rank", "name", "family", "space", "lo_edge", "hi_edge", "n_hypo", "n_path",
               "n_benign", "n_total", "precision_all", "precision_path", "ratio",
               "wilson_lb", "perm_p", "fdr_q", "anchor_in_band", "of_sensitive"]


def records_to_df(records):
    """Ranked table of readout best-bands (drops the in-memory membership array)."""
    rows = []
    for r in sorted(records, key=lambda r: -(r.get("wilson_lb") or -np.inf)):
        rows.append({k: r.get(k) for k in _TABLE_COLS if k != "rank"})
    df = pd.DataFrame(rows)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def write_ranked_table(records, path):
    df = records_to_df(records)
    df.to_csv(path, index=False)
    print(f"Wrote {path} ({len(df)} readouts)")
    return df


def plot_top_readouts(screen_data, records, out_dir, top_k, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    ranked = [r for r in records if r.get("wilson_lb") is not None]
    ranked = sorted(ranked, key=lambda r: -r["wilson_lb"])[:top_k]
    rng = np.random.default_rng(seed)
    cls = screen_data.cls
    n_written = 0
    for rank, r in enumerate(ranked, start=1):
        vals = screen_data.values[:, r["col"]]
        finite = np.isfinite(vals)
        y = rng.uniform(0, 1, size=len(vals))
        fig, ax = plt.subplots(figsize=(8, 2.6))
        ax.axvspan(r["lo_edge"], r["hi_edge"], color="0.85", zorder=0,
                   label=f"pure band [{r['lo_edge']:.3g}, {r['hi_edge']:.3g}]")
        for c in ("benign", "path", "hypo"):
            m = finite & (cls == c)
            ax.scatter(vals[m], y[m], s=10, c=CLASS_COLORS[c], alpha=0.6, linewidths=0,
                       label=f"{CLASS_LABEL[c]} (n={int(m.sum())})",
                       zorder=3 if c == "hypo" else 2)
        am = finite & screen_data.is_anchor
        if am.any():
            ax.scatter(vals[am], y[am], s=70, c="black", marker="D", zorder=4,
                       label=f"{screen_data.variant_id[am][0]} (anchor)")
        ax.set_yticks([])
        ax.set_xlabel(f"{r['name']}  [{r['family']}]")
        ax.set_title(
            f"#{rank}  purity(all)={r['precision_all']:.2f}  vs-path={r['precision_path']:.2f}  "
            f"hypo={r['n_hypo']} path={r['n_path']} ben={r['n_benign']}  "
            f"wilson_lb={r['wilson_lb']:.2f}  perm_p={r.get('perm_p', float('nan')):.3f}  "
            f"anchor_in={'Y' if r['anchor_in_band'] else 'N'}", fontsize=8)
        ax.legend(fontsize=6, loc="upper right", framealpha=0.9, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"rank{rank:02d}_{_safe(r['name'])}.png"), dpi=140)
        plt.close(fig)
        n_written += 1
    print(f"Wrote {n_written} jitter plot(s) to {out_dir}")


def _safe(name):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)[:60]


def write_report_md(records, ranked_df, shortlist, cfg, meta, path, n_top=25):
    n_readouts = len(records)
    n_with_band = int(ranked_df["wilson_lb"].notna().sum())
    anchor = cfg.get("anchor_id", "")
    n_anchor_bands = int(ranked_df["anchor_in_band"].fillna(False).sum())
    lines = [
        f"# Hypomorph band-purity screen: {cfg.get('name', '')}",
        "",
        f"- Universe: {meta.get('n_brca2')} BRCA2 feature variants "
        f"(screen over the labelled universe: hypo/path/benign).",
        f"- Readouts screened: {n_readouts} ({n_with_band} produced a band clearing "
        f"min_targets={cfg.get('min_targets')}).",
        f"- Anchor '{anchor}' falls in the best band of {n_anchor_bands} readouts.",
        f"- ESM models: {meta.get('esm_models', cfg.get('esm_models'))}. "
        f"OF assay position domain: {meta.get('of_domain')} "
        f"(OF-derived readouts extrapolate outside it).",
        "",
        "Ranking = Wilson lower bound of hypomorph-vs-all precision. `perm_p`/`fdr_q` are "
        "advisory family-wise significance (not a gate). `precision_path` = hypo vs "
        "pathogenics only. `ratio` = hypo:(path+benign).",
        "",
        f"## Top {n_top} readouts",
        "",
        "| rank | name | family | purity | vs-path | hypo | path | ben | wilson_lb | perm_p | fdr_q | anchor |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in ranked_df.head(n_top).iterrows():
        lines.append(
            f"| {r['rank']} | {r['name']} | {r['family']} | {r['precision_all']:.2f} | "
            f"{r['precision_path']:.2f} | {int(r['n_hypo'])} | {int(r['n_path'])} | "
            f"{int(r['n_benign'])} | {r['wilson_lb']:.3f} | {r['perm_p']:.3f} | "
            f"{r['fdr_q']:.3f} | {'Y' if r['anchor_in_band'] else 'N'} |")

    lines += ["", "## Most-corroborated hypomorphs (shortlist)", "",
              "Ranked by number of distinct readout families whose best pure band contains "
              "the variant, then top-K band hits. Anchor row marked.",
              "",
              "| variant | position | family_vote | families | topk_hits | anchor |",
              "|---|---|---|---|---|---|"]
    for _, r in shortlist.head(40).iterrows():
        lines.append(
            f"| {r['variant_id']} | {int(r['position'])} | {int(r['family_vote'])} | "
            f"{r['families']} | {int(r['topk_hits'])} | {'Y' if r['is_anchor'] else ''} |")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {path}")
