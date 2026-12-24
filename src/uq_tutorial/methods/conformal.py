"""Distribution-Free Conformal Prediction (Split & Locally-Weighted / Adaptive)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

ConformalKind = Literal["split", "adaptive"]


@dataclass(frozen=True)
class ConformalResult:
    """Output of Split or Adaptive (Locally-Weighted) Conformal Prediction."""

    kind: ConformalKind
    alpha: float
    n_cal: int
    quantile_level: float
    q_hat: float
    cal_scores: np.ndarray
    mean: np.ndarray
    half_widths: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> tuple[float, float]:
    """Compute exact finite-sample conformal quantile ceil((n + 1)(1 - alpha)) / n.

    Under exchangeability of calibration and test points, this guarantees:
        ``1 - alpha <= P(Y_test in C(X_test)) <= 1 - alpha + 1 / (n_cal + 1)``
    (Vovk et al., 2005; Angelopoulos & Bates, 2023).
    """
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n < 1:
        raise ValueError("Need at least 1 calibration score.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("`alpha` must lie strictly in (0, 1).")
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf"), 1.0
    level = min(1.0, rank / n)
    return float(s[max(rank - 1, 0)]), level


def split_conformal(
    y_cal: Sequence[float] | np.ndarray,
    y_pred_cal: Sequence[float] | np.ndarray,
    y_pred_test: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> ConformalResult:
    """Standard Split Conformal Prediction with absolute residual score s_i = |y_i - y_hat_i|.

    Produces constant-width prediction bands with exact finite-sample marginal
    coverage regardless of the underlying noise distribution or model misspecification.
    """
    yc = np.asarray(y_cal, dtype=float)
    ypc = np.asarray(y_pred_cal, dtype=float)
    ypt = np.asarray(y_pred_test, dtype=float)
    scores = np.abs(yc - ypc)
    q_hat, q_level = finite_sample_quantile(scores, alpha)
    half_widths = np.full_like(ypt, q_hat, dtype=float)
    return ConformalResult(
        kind="split",
        alpha=alpha,
        n_cal=len(scores),
        quantile_level=q_level,
        q_hat=q_hat,
        cal_scores=scores,
        mean=ypt,
        half_widths=half_widths,
        lower=ypt - half_widths,
        upper=ypt + half_widths,
        )


def adaptive_conformal(
    y_cal: Sequence[float] | np.ndarray,
    y_pred_cal: Sequence[float] | np.ndarray,
    sigma_cal: Sequence[float] | np.ndarray,
    y_pred_test: Sequence[float] | np.ndarray,
    sigma_test: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
    min_scale: float = 1e-8,
) -> ConformalResult:
    """Locally-Weighted (Adaptive) Conformal Prediction: s_i = |y_i - y_hat_i| / sigma_hat(x_i).

    Converts any heuristic uncertainty estimator ``sigma_hat(x)`` (such as
    FeatureDistanceUQ, GP std, FIM/Delta std, or Bootstrap std) into spatially
    adaptive intervals ``y_hat(x*) +/- q_hat * sigma_hat(x*)`` that inherit
    exact distribution-free finite-sample marginal coverage.
    """
    yc = np.asarray(y_cal, dtype=float)
    ypc = np.asarray(y_pred_cal, dtype=float)
    sc = np.maximum(np.asarray(sigma_cal, dtype=float), min_scale)
    ypt = np.asarray(y_pred_test, dtype=float)
    st = np.maximum(np.asarray(sigma_test, dtype=float), min_scale)

    scores = np.abs(yc - ypc) / sc
    q_hat, q_level = finite_sample_quantile(scores, alpha)
    half_widths = q_hat * st
    return ConformalResult(
        kind="adaptive",
        alpha=alpha,
        n_cal=len(scores),
        quantile_level=q_level,
        q_hat=q_hat,
        cal_scores=scores,
        mean=ypt,
        half_widths=half_widths,
        lower=ypt - half_widths,
        upper=ypt + half_widths,
    )


def conformal_coverage_experiment(
    y_pool: Sequence[float] | np.ndarray,
    y_pred_pool: Sequence[float] | np.ndarray,
    sigma_pool: Sequence[float] | np.ndarray | None = None,
    cal_fraction: float = 0.5,
    alpha: float = 0.05,
    n_trials: int = 200,
    seed: int = 1717,
) -> np.ndarray:
    """Simulate repeated exchangeable calibration/test splits to verify coverage distribution."""
    y = np.asarray(y_pool, dtype=float)
    yp = np.asarray(y_pred_pool, dtype=float)
    sd = None if sigma_pool is None else np.asarray(sigma_pool, dtype=float)
    n = len(y)
    n_cal = max(2, min(n - 2, int(round(cal_fraction * n))))
    rng = np.random.default_rng(seed)

    coverages = np.empty(n_trials, dtype=float)
    for trial in range(n_trials):
        perm = rng.permutation(n)
        cal_idx = perm[:n_cal]
        test_idx = perm[n_cal:]
        if sd is None:
            res = split_conformal(y[cal_idx], yp[cal_idx], yp[test_idx], alpha=alpha)
        else:
            res = adaptive_conformal(
                y[cal_idx], yp[cal_idx], sd[cal_idx], yp[test_idx], sd[test_idx], alpha=alpha
            )
        coverages[trial] = float(np.mean((y[test_idx] >= res.lower) & (y[test_idx] <= res.upper)))
    return coverages
