import os
import sys
from dataclasses import dataclass

import numpy as np

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from src.purity import screen_all_dimensions
from src.validate import validate_rules
from src.data import EmbeddingDataset


def _make_dataset(spaces, labels):
    n = len(labels)
    return EmbeddingDataset(
        variant_ids=np.array([f"v{i}" for i in range(n)]),
        gene=np.array(["TEST"] * n),
        label=labels,
        spaces=spaces,
    )


def test_permutation_gate_rejects_pure_noise():
    # No real signal anywhere: any "pure" rule the raw screen finds should fail to
    # validate once permutation p-values are attached, because permuting the (equally
    # meaningless) labels finds equally-good rules just as often.
    rng = np.random.default_rng(0)
    n_pos, n_neg = 135, 1311
    labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    X = rng.normal(0.0, 1.0, size=(n_pos + n_neg, 20))
    dataset = _make_dataset({"proj": X}, labels)

    rules = screen_all_dimensions(dataset.spaces, dataset.label, min_support=20, confidence=0.95)
    for r in rules:
        r["rule_id"] = f"{r['space']}_{r['dim']}_{r['direction']}"

    rules = validate_rules(
        dataset, rules, min_support=20, confidence=0.95,
        n_permutations=50, n_split_half_seeds=5,
        split_half_support_frac=0.5, split_half_precision_floor_frac=0.8,
        alpha=0.05, seed=0,
    )
    assert all(not r["validated"] for r in rules)


def test_split_half_and_permutation_accept_strong_signal():
    rng = np.random.default_rng(1)
    n_pos, n_neg = 135, 1311
    labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    # One clean separable dimension among noise dims.
    noise = rng.normal(0.0, 1.0, size=(n_pos + n_neg, 5))
    signal = np.concatenate([rng.normal(5.0, 0.2, n_pos), rng.normal(0.0, 1.0, n_neg)])
    X = np.column_stack([noise, signal])
    dataset = _make_dataset({"proj": X}, labels)

    rules = screen_all_dimensions(dataset.spaces, dataset.label, min_support=20, confidence=0.95)
    for r in rules:
        r["rule_id"] = f"{r['space']}_{r['dim']}_{r['direction']}"

    rules = validate_rules(
        dataset, rules, min_support=20, confidence=0.95,
        n_permutations=50, n_split_half_seeds=5,
        split_half_support_frac=0.5, split_half_precision_floor_frac=0.8,
        alpha=0.05, seed=0,
    )
    validated = [r for r in rules if r["validated"]]
    assert len(validated) >= 1
    assert any(r["dim"] == 5 for r in validated)
