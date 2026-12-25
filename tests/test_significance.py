"""Smoke tests for the significance module on synthetic forecasts with a known order."""
import numpy as np
import pytest

from graphtoolbox.evaluation import (
    diebold_mariano, bootstrap_metric, model_confidence_set, pairwise_dm,
    seed_time_uncertainty,
)


def _forecasts(seed=0):
    rng = np.random.default_rng(seed)
    T = 2000
    y = 500.0 + 100.0 * np.sin(np.arange(T) * 0.1)
    good = y + rng.standard_normal(T) * 2.0
    bad = y + rng.standard_normal(T) * 8.0
    good2 = y + np.random.default_rng(seed + 1).standard_normal(T) * 2.0
    return y, good, bad, good2


def test_dm_detects_clear_difference():
    y, good, bad, _ = _forecasts()
    r = diebold_mariano(good, bad, y, loss="squared", h=1, names=("good", "bad"))
    assert r.pvalue < 0.01
    assert r.better == "good"


def test_bootstrap_metric_interval_brackets_point():
    y, good, _, _ = _forecasts()
    r = bootstrap_metric(good, y, metric="rmse", n_boot=200, block_len=48, seed=0)
    assert r.se > 0
    assert r.ci_low <= r.point <= r.ci_high


def test_pairwise_dm_and_mcs_exclude_the_bad_model():
    y, good, bad, good2 = _forecasts()
    preds = {"good": good, "bad": bad, "good2": good2}

    pw = pairwise_dm(preds, y, loss="squared", h=1, correction="holm")
    assert pw["pvalue_adjusted"].loc["good", "bad"] < 0.05

    mcs = model_confidence_set(preds, y, loss="squared", alpha=0.10,
                               n_boot=300, block_len=48, seed=0)
    assert "bad" not in mcs.included
    assert "good" in mcs.included


def _seeded(rng, seeds, days, shift=0.0, sd_seed=0.15, H=24):
    """Forecasts [seeds, time] whose error level varies with the seed and with the day."""
    day = np.repeat(rng.normal(size=days), H)
    noise = rng.normal(size=(seeds, days * H))
    return [(1 + shift + sd_seed * rng.normal()) * (day + 0.5 * n) for n in noise]


def test_seed_time_uncertainty_adds_both_sources():
    rng, y = np.random.default_rng(0), np.zeros(60 * 24)
    a, b = _seeded(rng, 5, 60), _seeded(rng, 4, 60, shift=1.0)
    r = seed_time_uncertainty(a, y, block_len=24, n_boot=300)
    scores = [np.sqrt(np.mean(p ** 2)) for p in a]
    assert np.isclose(r.estimate, np.mean(scores)) and np.isclose(r.se_seed, np.std(scores, ddof=1) / 5 ** .5)
    assert np.isclose(r.se ** 2, r.se_seed ** 2 + r.se_time ** 2) and r.ci_low < r.estimate < r.ci_high and r.pvalue is None
    d, e = (seed_time_uncertainty(p, y, q, block_len=24, n_boot=300) for p, q in ((a, b), (b, a)))
    assert d.estimate < 0 and np.isclose(d.estimate, -e.estimate) and np.isclose(d.pvalue, e.pvalue) and d.pvalue < .05
    # Without variability between seeds, the error is that of the test period.
    same = seed_time_uncertainty([a[0]] * 3, y, block_len=24, n_boot=300)
    assert same.se_seed == 0 and np.isclose(same.se, bootstrap_metric(a[0], y, block_len=24, n_boot=300).se)
    with pytest.raises(ValueError, match="two seeds"):
        seed_time_uncertainty(a[:1], y)


def test_seed_time_uncertainty_keeps_its_level():
    """Two equal models: the test that ignores the seeds rejects too often, this one does not."""
    rng, y, H = np.random.default_rng(1), np.zeros(70 * 24), 24
    both, fixed = 0, 0
    for _ in range(100):
        a, b = _seeded(rng, 4, 70), _seeded(rng, 4, 70)
        both += seed_time_uncertainty(a, y, b, block_len=7 * H, n_boot=60).pvalue < .05
        fixed += diebold_mariano(a[0], b[0], y, h=H).pvalue < .05
    assert both <= 11 and fixed > 20
