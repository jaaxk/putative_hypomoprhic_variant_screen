# identify_true_hypomorphs

Finds embedding dimensions that carry a **pure, high-support signal** for a small set
of suspected-positive variants against a much larger unlabeled background, and uses
those dimensions to flag which suspected positives are corroborated by the embedding
space vs. which look indistinguishable from background.

Built for BRCA2 hypomorph triage (a curated panel of variants suspected to have a
partial-loss-of-function/hypomorphic phenotype, screened against ESM-C and a trained
contrastive projection head), but the analysis code has no gene- or model-specific
knowledge — it only consumes a standardized embeddings+labels table (see
[Input format](#input-format)).

## Why this works here

With only ~135 suspected positives against ~4000 background variants, a **pure**
region in some dimension — e.g. "dimension 73 > 0.4 catches 22 variants, 21 of which
are suspected positives" — is a strong, meaningful signal. That precision would be
unremarkable in a balanced dataset; here it's the whole point. The flip side is
multiple comparisons: screening ~1000+ dimensions x many thresholds against a
small positive class will turn up "pure" regions by chance alone if you don't correct
for it. This repo's core design is built around that tension:

1. **Screen** every dimension of every embedding space for the threshold that
   maximizes a support-gated purity score (`src/purity.py`).
2. **Validate** each candidate against two independent robustness checks
   (`src/validate.py`) before trusting it:
   - a **permutation test** that shuffles labels many times and rescreens everything
     each time, giving a null distribution of "the best purity you'd find by chance
     with this many dimensions and this sample size" — so each rule's p-value is
     already corrected for the whole multiple-comparisons family, not treated as an
     isolated test;
   - **split-half replication**: does the same fixed rule still hold up when the
     positive class is randomly halved, repeatedly?
3. **Call** each suspected positive `confirmed` only if it satisfies validated rules
   from at least two *independent* dimensions, or `discard`/ambiguous otherwise
   (`src/rules.py`).

## Input format

A single Parquet (or CSV) file with columns:

```
variant_id, gene, label, <space>_0, <space>_1, ..., <space>_{D-1}, ...
```

- `variant_id`: any string identifier, unique per row.
- `gene`: free-text label (not used by the algorithm; carried through for bookkeeping).
- `label`: binary, `1` = suspected positive (e.g. suspected hypomorph), `0` =
  background/other/unlabeled.
- Any number of embedding spaces, each a contiguous run of `<prefix>_<i>` columns
  (`i` = `0..D-1`). `src/data.py` discovers spaces from column-name prefixes, so a
  file can carry one embedding space or several (e.g. a raw model embedding and a
  learned projection) and both get screened.

This repo does not generate that file. For BRCA2, it's produced by
`dms_contrastive/inference/export_hypomorph_embeddings.py` (see
[Generating the BRCA2 input](#generating-the-brca2-input) below) — a script that
knows about ESM-C, the trained projection head, and BRCA2's variant/FASTA files.
Adding a new gene means writing an equivalent small export script over there (or
adapting that one); nothing in this repo changes.

## Usage

```bash
pip install -r requirements.txt   # or use the dms_contrastive Singularity overlay,
                                   # which already has every dependency here
python scripts/run_purity_screen.py --config configs/brca2_panelC.yaml
```

On the cluster, `slurm/run_purity_screen.sh [config_path]` runs the same thing as a
Slurm job (CPU-only; reuses the `dms_contrastive` Singularity overlay). The whole
screen is pure numpy/pandas/scipy — no GPU, no ESM-C, no model weights are touched
here.

Outputs land in `<output_dir>` (from the config):
- `pure_rules_ranked.csv` — every candidate rule that cleared `min_support`, with
  precision, Wilson lower bound, permutation p-value, and validation status.
- `variant_calls.csv` — one row per variant: how many distinct validated rules it
  satisfies, which ones, and its final call (`confirmed` / `discard` / `background`).
- `report.md` — a short human-readable summary with the top validated rules.
- `plots/*.png` — hypomorph-vs-background distribution plots for the top validated
  rules, with the chosen threshold marked.

### Config

See `configs/brca2_panelC.yaml` for the full set of knobs with inline explanations:
`min_support`, `confidence` (Wilson bound), `n_permutations`, split-half seeds and
tolerance fractions, `alpha` (validation significance cutoff), and
`min_rules_for_confirmed`.

### Adding a new gene / use case

1. Produce a Parquet file in the [input format](#input-format) above for the new
   gene — embeddings for your suspected-positive list plus a background pool, labeled
   0/1.
2. Copy `configs/brca2_panelC.yaml` to a new file, point `embeddings_path` at your new
   file, adjust `min_support`/`output_dir`/etc. as appropriate for your dataset size.
3. `python scripts/run_purity_screen.py --config configs/<your_new_config>.yaml`.

No code changes needed.

## Generating the BRCA2 input

`dms_contrastive/inference/export_hypomorph_embeddings.py` builds
`brca2_variant_embeddings.parquet` by:
- reusing the projections + raw ESM-C embeddings already cached in
  `brca2_embeddings.pkl` for the 6k DMS dataset's missense variants (background,
  `label=0`) — no re-embedding;
- reusing cached embeddings for any suspected-hypomorphic variant (panel-C list,
  `label=1`) already present in that cache, and running a fresh ESM-C + projection
  pass only for the (possibly zero) ones that aren't;
- excluding suspected-hypomorphic variants from the background pool, so a known
  positive is never also counted as a negative;
- computing the "raw ESM-C" feature as `mut_embs_raw - wt_embs_raw` (the mutation's
  effect on the embedding), not the raw mutant embedding alone — the raw embedding is
  dominated by *where* in the protein a variant sits rather than the *effect* of the
  substitution, and the delta is the same quantity the projection head itself
  consumes as input.

Run via `dms_contrastive/slurm/run_export_hypomorph_embeddings.sh` (needs the
`dms_contrastive` Singularity overlay + GPU only if new variants need embedding).

## Methodology notes / judgment calls

- **Wilson lower bound over raw precision.** A rule with 20/20 hits (exactly at the
  support floor) is noisier than one with 40/42; raw precision alone can't tell them
  apart, but the Wilson bound naturally discounts small samples.
- **"Confirmed" requires ≥2 independent (distinct-dimension) validated rules**, not
  just one. This is a conservative choice — it trades recall of true positives for
  confidence in the ones that are confirmed. `min_rules_for_confirmed` is
  configurable if you want a different trade-off.
- **The permutation test is a family-wise (max-statistic) test**, not a per-rule
  marginal test: for each of the `n_permutations` label shuffles, only the single
  best score across *all* dimensions/thresholds is kept, forming the null. This
  directly targets "what's the best purity I could find on pure noise, given this
  many things I'm testing" — the actual multiple-comparisons risk here.
- **Split-half replication uses a relaxed floor**, not the exact same `min_support`/
  precision (a random half of ~135 positives can't be expected to hit the exact same
  numbers as the full set). `split_half_support_frac` and
  `split_half_precision_floor_frac` control that slack; see the config for defaults.

## Tests

```bash
python -m pytest tests/
```

Synthetic tests cover: the Wilson bound's known values and its small-sample
discounting behavior, that a deliberately separable dimension is recovered with the
expected precision/support, that pure-noise dimensions never validate (the
permutation gate actually gates), and that strong synthetic signal does validate.
