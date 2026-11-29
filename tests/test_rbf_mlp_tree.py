import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rbf_mlp_comparison import RBFNetwork, outer_split, evaluate


def test_rbf_widths_and_probabilities_are_valid():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(80, 6))
    y = np.r_[np.zeros(40, dtype=int), np.ones(40, dtype=int)]
    model = RBFNetwork(n_centers=8, seed=5).fit(x, y)
    probability = model.predict_proba(x)
    assert model.sigma2_.shape == (8,)
    assert np.all(model.sigma2_ > 0)
    assert probability.shape == (80, 2)
    np.testing.assert_allclose(probability.sum(axis=1), 1)


def test_grouped_outer_split_has_no_group_overlap():
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(100), 4)
    x = rng.normal(size=(len(groups), 5))
    y = np.repeat(np.arange(100) % 2, 4)
    tr, te = outer_split(x, y, groups, 11)
    assert set(groups[tr]).isdisjoint(groups[te])
    assert len(np.unique(y[tr])) == len(np.unique(y[te])) == 2


def test_error_rate_matches_confusion_counts():
    y = np.array([0, 0, 1, 1])
    metrics, _ = evaluate(y, np.array([0.1, 0.8, 0.2, 0.9]))
    assert metrics["error_rate"] == (metrics["fp"] + metrics["fn"]) / len(y)
