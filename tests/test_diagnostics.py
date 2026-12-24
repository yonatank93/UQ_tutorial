"""Tests for MCMC equilibration/autocorrelation/convergence and UQ calibration diagnostics."""

import numpy as np

from uq_tutorial.diagnostics import (
    autocorr_function_1d,
    calibration_curve,
    effective_sample_size,
    empirical_coverage,
    evaluate_uq_predictions,
    gaussian_crps,
    gaussian_nll,
    integrated_autocorr_time,
    miscalibration_area,
    mser,
    rhat,
    sample_crps,
    split_rhat,
)


def test_mser_detects_initial_transient():
    rng = np.random.default_rng(7)
    transient = np.linspace(12.0, 0.0, 120)
    stationary = rng.normal(0.0, 1.0, size=1000)
    chain = np.concatenate([transient, stationary])
    dstar = mser(chain, dstep=5, batch_size=5)
    assert 60 <= dstar <= 220


def test_autocorr_ess_and_rhat_behavior():
    rng = np.random.default_rng(13)
    # Independent stationary chains -> tau ~ 1, R-hat ~ 1
    iid = rng.normal(0.0, 1.0, size=(8, 600, 2))
    tau = integrated_autocorr_time(iid, time_axis=1)
    ess = effective_sample_size(iid, time_axis=1)
    assert np.all(tau < 3.0)
    assert np.all(ess > 1500)
    assert 0.98 <= rhat(iid, time_axis=1) <= 1.05
    assert np.all(split_rhat(iid, time_axis=1) < 1.05)

    # Disjoint chains centered far apart -> R-hat >> 1
    bad = iid.copy()
    bad[:4] += 8.0
    assert rhat(bad, time_axis=1) > 5.0
    assert np.all(split_rhat(bad, time_axis=1) > 2.0)

    acf = autocorr_function_1d(iid[0, :, 0])
    assert np.isclose(acf[0], 1.0)


def test_calibration_metrics_perfect_vs_overconfident():
    rng = np.random.default_rng(99)
    n = 1500
    mu = np.zeros(n)
    true_sd = np.ones(n)
    y = rng.normal(mu, true_sd)

    well_cal = evaluate_uq_predictions(y, mu, true_sd, alpha=0.05)
    overconf = evaluate_uq_predictions(y, mu, 0.35 * true_sd, alpha=0.05)

    assert abs(well_cal.empirical_coverage - 0.95) < 0.03
    assert well_cal.miscalibration_area < 0.03
    assert overconf.miscalibration_area > 0.20
    assert well_cal.nll < overconf.nll
    assert well_cal.crps < overconf.crps

    # Sample CRPS matches exact Gaussian CRPS closely for large ensemble
    samples = rng.normal(0.0, 1.0, size=(400, 100))
    c_exact = gaussian_crps(y[:100], mu[:100], true_sd[:100])
    c_samp = sample_crps(y[:100], samples)
    assert abs(c_exact - c_samp) < 0.05

    nom, obs = calibration_curve(y, mu, true_sd)
    assert miscalibration_area(nom, obs) < 0.03
    assert empirical_coverage(y, -1.96 * true_sd, 1.96 * true_sd) > 0.92
    assert np.isfinite(gaussian_nll(y, mu, true_sd))
