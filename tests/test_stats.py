from __future__ import annotations

import math

import numpy as np
import pytest

from beyondalgo.stats.inference import (deflated_sharpe, expected_max_sharpe, holm, pbo_cscv, rank_biserial,
                                        sharpe_from_counts, stationary_bootstrap_counts, wilcoxon_paired)


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_wilcoxon_and_rank_biserial():
    a = np.arange(1, 13, dtype=float)
    res = wilcoxon_paired(a, np.zeros(12))
    assert res["p_value"] == pytest.approx(2 / 2 ** 12)
    assert res["rank_biserial"] == 1.0 and res["n_positive"] == 12
    assert rank_biserial(np.array([1.0, -1.0])) == 0.0
    assert wilcoxon_paired(np.ones(5), np.ones(5))["p_value"] == 1.0


def test_stationary_bootstrap_counts_properties():
    rng = np.random.default_rng(0)
    C = stationary_bootstrap_counts(200, 10, 300, rng)
    assert C.shape == (300, 200)
    assert (C.sum(axis=1) == 200).all()
    assert abs(C.mean() - 1.0) < 1e-12 and C.mean(axis=0).std() < 0.25


def test_sharpe_from_counts_identity_and_effect():
    rng = np.random.default_rng(1)
    R = rng.normal(0.001, 0.01, size=(3, 500))
    sr = sharpe_from_counts(np.ones((1, 500)), R, 365)[0]
    direct = R.mean(axis=1) / R.std(axis=1, ddof=1) * math.sqrt(365)
    np.testing.assert_allclose(sr, direct, rtol=1e-10)
    C = stationary_bootstrap_counts(500, 20, 400, rng)
    boots = sharpe_from_counts(C, R, 365)
    assert np.abs(boots.mean(axis=0) - direct).max() < 0.5


def test_dsr_penalises_more_trials():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0005, 0.01, 5000)
    few = deflated_sharpe(r, rng.normal(0, 0.01, 5))["dsr"]
    many = deflated_sharpe(r, rng.normal(0, 0.01, 1000))["dsr"]
    assert many < few
    assert expected_max_sharpe(1, 1.0) == 0.0
    assert expected_max_sharpe(100, 1.0) > expected_max_sharpe(10, 1.0) > 0


def test_pbo_noise_vs_skill():
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 0.01, size=(1600, 40))
    assert 0.25 < pbo_cscv(noise, 8)["pbo"] < 0.75
    skill = noise.copy()
    skill[:, 7] += 0.004
    assert pbo_cscv(skill, 8)["pbo"] < 0.05
    with pytest.raises(ValueError):
        pbo_cscv(noise, 7)
