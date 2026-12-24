"""Feature / Input-Space Distance-Based UQ with Distance-to-Error Calibration.

Estimates predictive uncertainty at query inputs x* from their standardized
feature-space distance to the training set (k-NN Euclidean, Mahalanobis, or
RBF kernel distance), then calibrates raw distance proxies to predictive error
scales sigma_hat(x*) via held-out calibration residuals (Janet et al., 2019).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

DistanceMetric = Literal["knn", "mahalanobis", "rbf_kernel"]


@dataclass(frozen=True)
class DistanceUQResult:
    """Calibrated distance-based uncertainty estimates for query inputs."""

    x_eval: np.ndarray
    mean: np.ndarray
    raw_distance: np.ndarray
    calibrated_std: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    alpha: float


class FeatureDistanceUQ:
    """Feature / input-space distance UQ estimator with NLL-calibrated error map.

    Standardizes training inputs ``X_train`` (zero mean, unit variance per feature),
    computes raw distance ``d(x*)`` to the training distribution, and fits a
    monotone error-scale model on calibration residuals ``|y_cal - y_hat_cal|``:
        ``sigma_hat(d) = sqrt(sigma_0^2 + (slope * d)^2)``
    by minimizing Gaussian negative log-likelihood on calibration data.
    """

    def __init__(
        self,
        metric: DistanceMetric = "knn",
        k: int = 3,
        rbf_length_scale: float = 1.0,
    ) -> None:
        self.metric: DistanceMetric = metric
        self.k = max(1, int(k))
        self.rbf_length_scale = float(rbf_length_scale)

        self._X_train_std: np.ndarray | None = None
        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None
        self._inv_cov: np.ndarray | None = None
        self.sigma_0_: float = 0.05
        self.slope_: float = 0.05
        self.is_calibrated_: bool = False

    @staticmethod
    def _ensure_2d(X: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return arr[:, np.newaxis] if arr.ndim == 1 else arr

    def fit(self, X_train: Sequence[float] | np.ndarray) -> FeatureDistanceUQ:
        """Fit feature standardization and training reference distribution."""
        X = self._ensure_2d(X_train)
        self._feat_mean = np.mean(X, axis=0)
        raw_std = np.std(X, axis=0, ddof=0)
        self._feat_std = np.where(raw_std > 1e-12, raw_std, 1.0)
        self._X_train_std = (X - self._feat_mean) / self._feat_std

        n, d = self._X_train_std.shape
        if n > d:
            cov = np.atleast_2d(np.cov(self._X_train_std, rowvar=False))
        else:
            cov = np.eye(d, dtype=float)
        cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(d, dtype=float)
        self._inv_cov = np.linalg.inv(cov)
        return self

    def raw_distance(self, X_eval: Sequence[float] | np.ndarray) -> np.ndarray:
        """Compute uncalibrated feature-space distance proxy d(x*) >= 0."""
        if self._X_train_std is None or self._feat_mean is None or self._feat_std is None:
            raise RuntimeError("Call `.fit(X_train)` before computing distances.")
        X_q = (self._ensure_2d(X_eval) - self._feat_mean) / self._feat_std
        diff = X_q[:, np.newaxis, :] - self._X_train_std[np.newaxis, :, :]  # (nq, ntrain, d)
        euclid = np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0))

        if self.metric == "knn":
            k_eff = min(self.k, self._X_train_std.shape[0])
            nearest = np.partition(euclid, kth=k_eff - 1, axis=1)[:, :k_eff]
            return np.mean(nearest, axis=1)

        if self.metric == "mahalanobis":
            # Mahalanobis distance to the training centroid (elliptical OOD distance)
            assert self._inv_cov is not None
            quad = np.einsum("ij,jk,ik->i", X_q, self._inv_cov, X_q)
            return np.sqrt(np.maximum(quad, 0.0))

        if self.metric == "rbf_kernel":
            # Kernel similarity distance: sqrt(1 - max_i k(x*, x_i)) in [0, 1]
            ls = max(self.rbf_length_scale, 1e-6)
            sim = np.exp(-0.5 * (euclid / ls) ** 2)
            return np.sqrt(np.maximum(1.0 - np.max(sim, axis=1), 0.0))

        raise ValueError(f"Unknown distance metric {self.metric!r}.")

    def calibrate(
        self,
        X_cal: Sequence[float] | np.ndarray,
        abs_residuals_cal: Sequence[float] | np.ndarray,
    ) -> FeatureDistanceUQ:
        """Calibrate sigma_hat(d) = sqrt(sigma_0^2 + (slope * d)^2) via calibration NLL."""
        d_cal = self.raw_distance(X_cal)
        err = np.asarray(abs_residuals_cal, dtype=float)
        err2 = err * err
        rms_fallback = max(float(np.sqrt(np.mean(err2))), 1e-4)

        def nll(params: np.ndarray) -> float:
            s0 = float(np.exp(params[0]))
            sl = float(np.exp(params[1]))
            var = s0 * s0 + (sl * d_cal) ** 2
            return float(0.5 * np.mean(np.log(2.0 * np.pi * var) + err2 / var))

        x0 = np.log([0.7 * rms_fallback, max(0.3 * rms_fallback, 1e-4)])
        res = minimize(
            nll,
            x0,
            method="L-BFGS-B",
            bounds=[(np.log(1e-5), np.log(10.0)), (np.log(1e-6), np.log(10.0))],
        )
        if res.success and np.all(np.isfinite(res.x)):
            self.sigma_0_ = float(np.exp(res.x[0]))
            self.slope_ = float(np.exp(res.x[1]))
        else:
            self.sigma_0_ = rms_fallback
            self.slope_ = 0.0
        self.is_calibrated_ = True
        return self

    def predict(
        self,
        X_eval: Sequence[float] | np.ndarray,
        y_pred_eval: Sequence[float] | np.ndarray,
        alpha: float = 0.05,
    ) -> DistanceUQResult:
        """Return calibrated predictive std and (1 - alpha) prediction intervals."""
        d = self.raw_distance(X_eval)
        mu = np.asarray(y_pred_eval, dtype=float)
        sd = np.sqrt(self.sigma_0_**2 + (self.slope_ * d) ** 2)
        z = float(norm.ppf(1.0 - 0.5 * alpha))
        return DistanceUQResult(
            x_eval=np.asarray(X_eval, dtype=float),
            mean=mu,
            raw_distance=d,
            calibrated_std=sd,
            lower=mu - z * sd,
            upper=mu + z * sd,
            alpha=alpha,
        )
