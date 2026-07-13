"""Synthetic end-to-end plumbing test for the stage-2b screen (no GPU / no artifacts).

Fabricates a ScreenData with a known separable readout and exercises the exact code path
run_hypomorph_screen.py uses: band sweep -> permutation null -> significance ->
corroboration -> report writing. Catches interface bugs (record keys, col indexing,
membership handling, plot/markdown formatting) without a SLURM round-trip.
"""

import os
import sys
import tempfile

import numpy as np

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from hypo.features.readouts import ScreenData
from hypo.bands import BinnedReadout, sweep_readout, band_membership
from hypo.stats import permutation_null_by_family, assign_significance
from hypo import report, corroborate


def _make_screen(seed=0):
    rng = np.random.default_rng(seed)
    n_hypo, n_path, n_benign = 30, 200, 800
    N = n_hypo + n_path + n_benign
    cls = np.array(["hypo"] * n_hypo + ["path"] * n_path + ["benign"] * n_benign)
    variant_id = np.array([f"V{i}" for i in range(N)])
    variant_id[0] = "Y3035S"
    is_anchor = variant_id == "Y3035S"
    position = rng.integers(2400, 3200, size=N)

    # readout 0: strongly separable (hypos tight interval); readouts 1..5: noise
    sep = np.empty(N)
    sep[:n_hypo] = rng.normal(0, 0.05, n_hypo)
    sep[n_hypo:] = np.concatenate([rng.normal(-3, 0.5, (N - n_hypo) // 2),
                                   rng.normal(3, 0.5, N - n_hypo - (N - n_hypo) // 2)])
    noise = rng.normal(size=(N, 5))
    values = np.column_stack([sep, noise])
    meta = ([{"name": "sep", "family": "distance", "space": "esmc_delta", "of_sensitive": False}]
            + [{"name": f"noise{i}", "family": "rawdim_esmc", "space": "esmc_delta",
                "of_sensitive": False} for i in range(5)])
    return ScreenData(variant_id, cls, position, is_anchor, values, meta)


def test_stage2b_end_to_end(tmp_path=None):
    sd = _make_screen()
    y_hypo, y_path, y_benign = sd.y("hypo"), sd.y("path"), sd.y("benign")

    records, binned_list, families = [], [], []
    for col in range(sd.values.shape[1]):
        m = sd.meta[col]
        b = BinnedReadout.build(sd.values[:, col], 40)
        binned_list.append(b)
        families.append(m["family"])
        rec = {"col": col, "name": m["name"], "family": m["family"], "space": m["space"],
               "of_sensitive": m["of_sensitive"], "wilson_lb": None, "membership": None,
               "anchor_in_band": False}
        if b is not None:
            res = sweep_readout(b, y_hypo, y_path, y_benign, 5, 0.95)
            if res is not None:
                mem = band_membership(b, res["lo_bin"], res["hi_bin"])
                rec.update(res)
                rec["membership"] = mem
                rec["anchor_in_band"] = bool(mem[sd.is_anchor].any())
        records.append(rec)

    null = permutation_null_by_family(binned_list, families, y_hypo, 5, 0.95, 100, 0)
    assign_significance(records, null)

    # the separable readout should be the top-ranked and clearly significant
    ranked = sorted([r for r in records if r["wilson_lb"] is not None],
                    key=lambda r: -r["wilson_lb"])
    assert ranked[0]["name"] == "sep"
    assert ranked[0]["perm_p"] <= 0.05

    per_variant, shortlist = corroborate.compute(sd, records, top_k=3)
    assert (shortlist["cls"] == "hypo").all()
    assert "family_vote" in shortlist.columns

    out = tmp_path or tempfile.mkdtemp()
    ranked_df = report.write_ranked_table(records, os.path.join(out, "ranked.csv"))
    report.plot_top_readouts(sd, records, os.path.join(out, "plots"), top_k=2)
    report.write_report_md(records, ranked_df, shortlist,
                           {"name": "test", "anchor_id": "Y3035S", "min_targets": 5},
                           {"n_brca2": sd.values.shape[0], "of_domain": (2400, 3200),
                            "esm_models": ["esmc"]},
                           os.path.join(out, "report.md"))
    assert os.path.exists(os.path.join(out, "report.md"))
    assert os.path.exists(os.path.join(out, "plots", "rank01_sep.png"))
