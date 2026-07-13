# Putative hypomorph screen

Triage a list of *suspected* variants down to the ones a **panel of 1-D readouts** most
strongly corroborates, by finding readout value-ranges ("bands") that are **pure** in the
suspected class and that also capture a known-true anchor.

Built for BRCA2 hypomorph triage: we have ~135 panel-C suspected hypomorphs, exactly one
literature-confirmed hypomorph (**Y3035S**), and a background of confidently pathogenic
and benign BRCA2 variants. If some readout has a value band that is almost all hypomorphs
*and* contains Y3035S, the other variants in that band are strong experimental candidates.
The analysis code is gene-agnostic — point the config at another gene's files to reuse it.

## Idea

For every 1-D readout (see [Readout battery](#readout-battery)) we quantile-bin the
values and sweep every contiguous two-sided band `[lo, hi]`. A band that holds at least
`min_targets` hypomorphs is scored by the **Wilson lower bound of hypomorph precision**
(hypo / all in band); we also report hypo-vs-pathogenic precision, the raw hypo:non-hypo
ratio, per-class counts, and whether the anchor (Y3035S) is in the band. Readouts are
ranked by that Wilson bound. An advisory **per-family permutation p-value / FDR** flags
bands likely to be chance (with `min_targets` small and thousands of readouts, some pure
bands appear by chance). Finally each hypomorph gets a **corroboration score** = how many
independent readout families' best pure band it falls into, producing a shortlist.

## Pipeline (two stages)

The work splits into a GPU embedding stage and a CPU analysis stage.

```
GPU  stage 1   scripts/extract_variant_features.py     slurm/extract_embeddings.sbatch
     stage 1b  scripts/extract_training_embeddings.py  slurm/extract_training_embeddings.sbatch
CPU  stage 2a  scripts/build_training_artifacts.py  }  slurm/run_analysis.sbatch
     stage 2b  scripts/run_hypomorph_screen.py      }
```

- **Stage 1 (GPU)** embeds the BRCA2 feature set (3-class universe + the OrganismalFitness
  assay variants) with **ESM-C, ESM2, and ESM-1b**, storing mut/wt mean-pooled embeddings,
  masked-marginal LLR, and the ESM-C contrastive **projection**. `window_size=1000` matches
  the projection checkpoint and ESM's context limit.
- **Stage 1b (GPU)** embeds a **subsample** of the multi-gene training data (ClinVar +
  the 5 ProteinGym selection types) with ESM-C, so classifiers/probes/centroids can be
  fit in the same space. WT sequences are reconstructed from ProteinGym/ClinVar metadata.
- **Stage 2a (CPU)** fits the readout models (classifiers, regression probes, hi/lo
  centroids) over the ESM-C delta and the projection (+ ESM2/ESM-1b delta for the
  BRCA2-intrinsic centroids). Only the 135 suspected hypomorphs are excluded from training.
- **Stage 2b (CPU)** assembles the readout matrix, runs the band sweep + permutation null,
  writes the ranked table, top-20 jitter plots, and the corroboration shortlist.

Run it:

```bash
sbatch slurm/extract_embeddings.sbatch          configs/brca2_panelC.yaml --force
sbatch slurm/extract_training_embeddings.sbatch configs/brca2_panelC.yaml --force
# once both GPU jobs finish:
sbatch slurm/run_analysis.sbatch                configs/brca2_panelC.yaml --force
```

## Readout battery

Each readout is one scalar per variant; the `family` tag drives the per-family null and
de-correlated corroboration.

| family | readouts | ESM models |
|---|---|---|
| `rawdim_<model>` | each dimension of the mut-wt delta embedding | ESM-C, ESM2, ESM-1b |
| `projdim` | each dimension of the 256-d contrastive projection | ESM-C only |
| `classifier` | decision score of linear classifiers: ClinVar path/benign (multi-gene), BRCA2-OF hi/lo quartile, Sounak BRCA2 path/benign — over ESM-C delta **and** projection | ESM-C only |
| `regressor` | predicted value of ridge probes: BRCA2-OF + 5 selection types (per-assay z-scored) — over delta **and** projection | ESM-C only |
| `distance` | cosine & euclidean to each hi/lo centroid + signed hi→lo axis, for {WT, OF-BRCA2, Sounak-BRCA2, 5 selection types, ClinVar}; plus ‖delta‖ | ESM-C full; ESM2/ESM-1b for WT / OF-BRCA2 / Sounak-BRCA2 only |
| `llr` | ESM masked-marginal log-likelihood ratio | ESM-C, ESM2, ESM-1b |
| `alphamissense` | AlphaMissense pathogenicity score | n/a |

**Tiering:** ESM-C gets the full battery (its cached/computable training data supports the
learned readouts). ESM2/ESM-1b — which lack multi-gene training embeddings — contribute
only BRCA2-intrinsic readouts (raw dims, LLR, and distances to WT / OF-BRCA2 / Sounak-BRCA2
centroids computed from BRCA2 variants alone).

## Outputs (`results/<name>/`)

- `ranked_readouts.csv` — every readout's best band: edges, per-class counts, precision
  (vs-all and vs-path), ratio, Wilson LB, `perm_p`, `fdr_q`, `anchor_in_band`, `of_sensitive`.
- `plots/rankNN_*.png` — top-20 jitter plots: variants at their readout value with y-jitter,
  coloured hypo=yellow / pathogenic=red / benign=blue, **Y3035S in black on top**, pure band shaded.
- `variant_corroboration.csv` — per variant: `family_vote`, contributing families, `topk_hits`.
- `hypomorph_shortlist.csv` — the 135 hypomorphs ranked by corroboration (anchor flagged).
- `report.md` — human summary: top readouts + shortlist.

## Methodology notes / judgment calls

- **Wilson lower bound, not raw precision** — a 5/5 band is noisier than 40/42; the Wilson
  bound discounts small samples so ranking prefers the reliable band. (`hypo/purity.py`)
- **Quantile bins** — ESM delta dimensions are heavy-tailed; equal-width bins would pile
  ~all variants into one bin, so bins are equal-frequency (`n_bins` configurable, default 100).
- **`min_targets=5`** — deliberately small (we expect only a few true hypomorphs in a pure
  pocket); the permutation `perm_p`/`fdr_q` columns are how you tell real bands from chance.
- **Purity vs-all is the rank statistic; vs-pathogenic is reported alongside** — hypomorphs
  sit near pathogenics on damage axes, so a band pure vs benign can still be full of
  pathogenics. Watch `precision_path` to see true hypomorph-vs-pathogenic separation.
- **Leakage** — only the 135 suspected hypomorphs are excluded from every training set;
  BRCA2 pathogenic/benign variants remain in training (per project decision), so
  classifier/probe readouts fit their background in-sample and may be mildly optimistic —
  the held-out hypomorphs (incl. Y3035S) are the honest signal.
- **OF domain mismatch** — the OrganismalFitness (Erwood) assay covers ~aa 388–2654 while
  panel-C spans ~2479–3216, so OF-derived readouts extrapolate for the upper half of the
  panel. Those readouts are tagged `of_sensitive`; treat them cautiously there.
- **Corroboration counts distinct families**, not raw bands, so a single correlated concept
  (e.g. OF as dim+classifier+probe+centroid) can't dominate the score.
- **Y3035S is reported, never gated** — n=1 has no statistical power; band membership is
  evidence to read, not a filter.

## Tests

```bash
python -m pytest tests/     # inside the dms_contrastive Singularity overlay
```

Covers the Wilson bound, the prefix-sum band sweep vs a brute-force reference, quantile
binning edge cases, the permutation null gating signal vs noise, and a synthetic
end-to-end run of the stage-2b screen (sweep → significance → corroboration → report).

## Environment

CPU stages and tests reuse the `dms_contrastive` Singularity overlay
(`/scratch/jv2807/dms_singularity/dms_contrastive.ext3`), which already has numpy/pandas/
scipy/scikit-learn/torch/transformers. GPU stages additionally load ESM-C
(`Synthyra/ESMplusplus_large`), ESM2 (`facebook/esm2_t33_650M_UR50D`) and ESM-1b
(`facebook/esm1b_t33_650M_UR50S`), and the trained projection head at
`/scratch/jv2807/dms_contrastive_results/BEST_clinvar2_nolora_5epochs`.
