import numpy as np
import pytest

from regsci_atlas.analytics.stance_conformal import (
    calibrate_quantile, predict_sets, resampled_coverage, summarize_coverage, naive_cumulative_sets)


def test_split_conformal_empirical_coverage():
    rng = np.random.default_rng(42)
    n_cal, n_test, k = 150, 150, 3
    alpha = 0.10
    coverages = []
    for _ in range(50):
        probs = rng.dirichlet(np.ones(k), size=n_cal + n_test)
        labels = np.array([rng.choice(k, p=p) for p in probs])
        q_hat = calibrate_quantile(probs[:n_cal], labels[:n_cal], alpha=alpha)
        psets = predict_sets(probs[n_cal:], q_hat)
        cov = np.mean([y in s for y, s in zip(labels[n_cal:], psets)])
        coverages.append(cov)
    assert float(np.mean(coverages)) >= (1.0 - alpha) - 0.02


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
def test_protocol_200_splits_meet_nominal(alpha):
    """Protocol gate: n=200 (100 cal / 100 test), 200 random splits,
    mean coverage >= 1 - alpha (with Monte-Carlo slack 0.01)."""
    rng = np.random.default_rng(7)
    probs = rng.dirichlet(np.ones(3) * 0.7, size=200)
    labels = np.array([rng.choice(3, p=p) for p in probs])
    res = resampled_coverage(probs, labels, alphas=(alpha,), n_splits=200, n_cal=100, seed=1)
    s = summarize_coverage(res)
    conf = s[s.method == "split_conformal"].iloc[0]
    assert conf.mean_coverage >= 1 - alpha - 0.01
    assert 1.0 <= conf.mean_set_size <= 3.0


def test_quantile_infinite_when_n_too_small():
    probs = np.full((5, 3), 1 / 3)
    assert calibrate_quantile(probs, np.zeros(5, int), alpha=0.05) == float("inf")
    assert predict_sets(probs, float("inf")) == [[0, 1, 2]] * 5


def test_sector_conditional_columns_and_gap():
    rng = np.random.default_rng(3)
    probs = rng.dirichlet(np.ones(3), size=200)
    labels = np.array([rng.choice(3, p=p) for p in probs])
    groups = np.array(["A", "B"] * 100)
    res = resampled_coverage(probs, labels, groups=groups, alphas=(0.1,), n_splits=20, n_cal=100)
    assert {"cov[A]", "cov[B]"} <= set(res.columns)
    s = summarize_coverage(res)
    assert s.loc[s.method == "split_conformal", "worst_group"].iloc[0] in {"A", "B"}


def test_naive_cumulative_reaches_mass():
    p = np.array([[0.5, 0.3, 0.2]])
    assert naive_cumulative_sets(p, 0.2) == [[0, 1]]
    assert naive_cumulative_sets(p, 0.6) == [[0]]
