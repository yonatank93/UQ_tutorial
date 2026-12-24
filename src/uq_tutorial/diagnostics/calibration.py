"""Quantitative UQ evaluation & calibration diagnostics.

Implements proper scoring rules and calibration metrics to evaluate whether
uncertainty estimates are trustworthy and informative:
  - Empirical Coverage vs. Nominal Level
  - Reliability / Calibration Curves & Miscalibration Area (ECE-like integral)
  - Sharpness (Mean Prediction Interval Width)
  - Gaussian Negative Log-Likelihood (NLL)
  - Continuous Ranked Probability Score (CRPS — exact Gaussian & empirical samples)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class CalibrationSummary:
    """Comprehensive UQ evaluation scorecard on a held-out test set."""

    nominal_coverage: float
    empirical_coverage: float
    mean_interval_width: float
    miscalibration_area: float
    nll: float
    crps: float
    rmse: float
    nominal_levels: np.ndarray
    observed_levels: np.ndarray


def empirical_coverage(
    y_true: Sequence[float] | np.ndarray,
    lower: Sequence[float] | np.ndarray,
    upper: Sequence[float] | np.ndarray,
) -> float:
    """Fraction of ground-truth targets falling inside [lower, upper]."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_interval_width(
    lower: Sequence[float] | np.ndarray,
    upper: Sequence[float] | np.ndarray,
) -> float:
    """Sharpness metric: average width of prediction intervals (smaller is sharper)."""
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return float(np.mean(hi - lo))


def calibration_curve(
    y_true: Sequence[float] | np.ndarray,
    mean: Sequence[float] | np.ndarray,
    std: Sequence[float] | np.ndarray,
    nominal_levels: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute reliability diagram (nominal vs. observed central interval coverage)."""
    y = np.asarray(y_true, dtype=float)
    mu = np.asarray(mean, dtype=float)
    sd = np.maximum(np.asarray(std, dtype=float), 1e-12)
    levels = (
        np.linspace(0.05, 0.99, 25)
        if nominal_levels is None
        else np.asarray(nominal_levels, dtype=float)
    )
    abs_z = np.abs((y - mu) / sd)
    z_thresh = norm.ppf(0.5 + 0.5 * levels)
    observed = np.array([float(np.mean(abs_z <= z)) for z in z_thresh], dtype=float)
    return levels, observed


def miscalibration_area(
    nominal_levels: Sequence[float] | np.ndarray,
    observed_levels: Sequence[float] | np.ndarray,
) -> float:
    """Integrated absolute calibration error: integral |observed(p) - p| dp."""
    nom = np.asarray(nominal_levels, dtype=float)
    obs = np.asarray(observed_levels, dtype=float)
    # Include endpoints (0, 0) and (1, 1) for a consistent [0, 1] integral
    nom_ext = np.concatenate([[0.0], nom, [1.0]])
    obs_ext = np.concatenate([[0.0], obs, [1.0]])
    return float(np.trapezoid(np.abs(obs_ext - nom_ext), nom_ext))


def gaussian_nll(
    y_true: Sequence[float] | np.ndarray,
    mean: Sequence[float] | np.ndarray,
    std: Sequence[float] | np.ndarray,
) -> float:
    """Mean Gaussian Negative Log-Likelihood (proper scoring rule; lower is better)."""
    y = np.asarray(y_true, dtype=float)
    mu = np.asarray(mean, dtype=float)
    var = np.maximum(np.asarray(std, dtype=float), 1e-12) ** 2
    return float(np.mean(0.5 * (np.log(2.0 * np.pi * var) + ((y - mu) ** 2) / var)))


def gaussian_crps(
    y_true: Sequence[float] | np.ndarray,
    mean: Sequence[float] | np.ndarray,
    std: Sequence[float] | np.ndarray,
) -> float:
    """Mean exact Gaussian CRPS (Gneiting & Raftery, 2007; lower is better)."""
    y = np.asarray(y_true, dtype=float)
    mu = np.asarray(mean, dtype=float)
    sd = np.maximum(np.asarray(std, dtype=float), 1e-12)
    z = (y - mu) / sd
    crps = sd * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def sample_crps(
    y_true: Sequence[float] | np.ndarray,
    samples: np.ndarray,
) -> float:
    """Empirical CRPS from predictive sample ensembles of shape (n_samples, n_points)."""
    y = np.asarray(y_true, dtype=float)
    S = np.asarray(samples, dtype=float)
    if S.ndim != 2 or S.shape[1] != len(y):
        raise ValueError("`samples` must have shape (n_samples, len(y_true)).")
    n_s = S.shape[0]
    term1 = np.mean(np.abs(S - y[np.newaxis, :]), axis=0)
    # Fast O(n_s log n_s) pairwise average |X - X'| via sorted order statistics
    S_sorted = np.sort(S, axis=0)
    idx = np.arange(n_s, dtype=float)[:, np.newaxis]
    weights = 2.0 * idx - (n_s - 1.0)
    term2 = np.sum(weights * S_sorted, axis=0) / (n_s * n_s)
    return float(np.mean(term1 - term2))


def evaluate_uq_predictions(
    y_true: Sequence[float] | np.ndarray,
    mean: Sequence[float] | np.ndarray,
    std: Sequence[float] | np.ndarray | None = None,
    lower: Sequence[float] | np.ndarray | None = None,
    upper: Sequence[float] | np.ndarray | None = None,
    alpha: float = 0.05,
) -> CalibrationSummary:
    """Evaluate a UQ method's predictions with coverage, sharpness, calibration & proper scores."""
    y = np.asarray(y_true, dtype=float)
    mu = np.asarray(mean, dtype=float)
    z_alpha = float(norm.ppf(1.0 - 0.5 * alpha))

    if std is None:
        if lower is None or upper is None:
            raise ValueError("Provide either `std` or both `lower` and `upper`.")
        lo = np.asarray(lower, dtype=float)
        hi = np.asarray(upper, dtype=float)
        sd = np.maximum(0.5 * (hi - lo) / z_alpha, 1e-12)
    else:
        sd = np.maximum(np.asarray(std, dtype=float), 1e-12)
        lo = mu - z_alpha * sd if lower is None else np.asarray(lower, dtype=float)
        hi = mu + z_alpha * sd if upper is None else np.asarray(upper, dtype=float)

    nom, obs = calibration_curve(y, mu, sd)
    return CalibrationSummary(
        nominal_coverage=1.0 - alpha,
        empirical_coverage=empirical_coverage(y, lo, hi),
        mean_interval_width=mean_interval_width(lo, hi),
        miscalibration_area=miscalibration_area(nom, obs),
        nll=gaussian_nll(y, mu, sd),
        crps=gaussian_crps(y, mu, sd),
        rmse=float(np.sqrt(np.mean((y - mu) ** 2))),
        nominal_levels=nom,
        observed_levels=obs,
    )
