"""Gaussian Process Regression (GPR) for nonparametric Bayesian UQ."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm

KernelKind = Literal["rbf", "matern32", "matern52"]


@dataclass(frozen=True)
class GPPredictionResult:
    """Posterior predictive distribution from Gaussian Process Regression."""

    x_eval: np.ndarray
    mean: np.ndarray
    epistemic_std: np.ndarray
    total_std: np.ndarray
    conf_lower: np.ndarray
    conf_upper: np.ndarray
    pred_lower: np.ndarray
    pred_upper: np.ndarray
    alpha: float


def _pairwise_distance(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    diff = X1[:, np.newaxis, :] - X2[np.newaxis, :, :]
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0))


def compute_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    kernel: KernelKind,
    length_scale: float,
    output_scale: float,
) -> np.ndarray:
    """Evaluate stationary isotropic kernel matrix K(X1, X2)."""
    r = _pairwise_distance(X1, X2) / max(length_scale, 1e-6)
    s2 = output_scale**2
    if kernel == "rbf":
        return s2 * np.exp(-0.5 * r * r)
    if kernel == "matern32":
        z = np.sqrt(3.0) * r
        return s2 * (1.0 + z) * np.exp(-z)
    if kernel == "matern52":
        z = np.sqrt(5.0) * r
        return s2 * (1.0 + z + (z * z) / 3.0) * np.exp(-z)
    raise ValueError(f"Unknown kernel {kernel!r}; choose 'rbf', 'matern32', or 'matern52'.")


class GaussianProcessRegressor:
    """Clean, transparent exact Gaussian Process Regressor with epistemic/aleatoric split.

    Supports RBF, Matérn-3/2, and Matérn-5/2 kernels, Cholesky posterior solves,
    and Type-II maximum likelihood (log marginal likelihood) hyperparameter tuning.
    """

    def __init__(
        self,
        kernel: KernelKind = "rbf",
        length_scale: float = 0.8,
        output_scale: float = 0.5,
        noise_std: float = 0.05,
        optimize_hyperparams: bool = True,
        jitter: float = 1e-8,
    ) -> None:
        self.kernel: KernelKind = kernel
        self.length_scale = float(length_scale)
        self.output_scale = float(output_scale)
        self.noise_std = float(noise_std)
        self.optimize_hyperparams = bool(optimize_hyperparams)
        self.jitter = float(jitter)

        self._X_train: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._cho: tuple[np.ndarray, bool] | None = None
        self._alpha_vec: np.ndarray | None = None
        self.log_marginal_likelihood_: float = float("nan")

    @staticmethod
    def _ensure_2d(X: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return arr[:, np.newaxis] if arr.ndim == 1 else arr

    def _neg_log_marginal_likelihood(
        self,
        log_params: np.ndarray,
        X: np.ndarray,
        y_centered: np.ndarray,
        fix_noise: bool,
    ) -> float:
        ls = float(np.exp(log_params[0]))
        os = float(np.exp(log_params[1]))
        ns = self.noise_std if fix_noise else float(np.exp(log_params[2]))
        K = compute_kernel(X, X, self.kernel, ls, os)
        K[np.diag_indices_from(K)] += ns**2 + self.jitter
        try:
            cho = cho_factor(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12
        alpha = cho_solve(cho, y_centered, check_finite=False)
        log_det = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))
        n = len(y_centered)
        return float(0.5 * np.dot(y_centered, alpha) + 0.5 * log_det + 0.5 * n * np.log(2.0 * np.pi))

    def fit(
        self,
        X_train: Sequence[float] | np.ndarray,
        y_train: Sequence[float] | np.ndarray,
        noise_std: float | Sequence[float] | np.ndarray | None = None,
    ) -> GaussianProcessRegressor:
        """Fit exact GP posterior and optionally optimize kernel hyperparameters."""
        X = self._ensure_2d(X_train)
        y = np.asarray(y_train, dtype=float)
        if len(X) != len(y):
            raise ValueError("X_train and y_train must have the same number of samples.")

        self._X_train = X
        self._y_mean = float(np.mean(y))
        y_c = y - self._y_mean

        fix_noise = noise_std is not None
        if noise_std is not None:
            noise_vec = (
                np.full(len(y), float(noise_std), dtype=float)
                if np.ndim(noise_std) == 0
                else np.asarray(noise_std, dtype=float)
            )
            self.noise_std = float(np.mean(noise_vec))
        else:
            noise_vec = None

        if self.optimize_hyperparams:
            if fix_noise:
                x0 = np.log([self.length_scale, self.output_scale])
                bounds = [(np.log(0.05), np.log(15.0)), (np.log(0.02), np.log(10.0))]
            else:
                x0 = np.log([self.length_scale, self.output_scale, self.noise_std])
                bounds = [
                    (np.log(0.05), np.log(15.0)),
                    (np.log(0.02), np.log(10.0)),
                    (np.log(1e-3), np.log(2.0)),
                ]
            res = minimize(
                self._neg_log_marginal_likelihood,
                x0,
                args=(X, y_c, fix_noise),
                method="L-BFGS-B",
                bounds=bounds,
            )
            if np.isfinite(res.fun):
                self.length_scale = float(np.exp(res.x[0]))
                self.output_scale = float(np.exp(res.x[1]))
                if not fix_noise:
                    self.noise_std = float(np.exp(res.x[2]))

        K = compute_kernel(X, X, self.kernel, self.length_scale, self.output_scale)
        diag_noise = (noise_vec**2) if noise_vec is not None else (self.noise_std**2)
        K[np.diag_indices_from(K)] += diag_noise + self.jitter
        self._cho = cho_factor(K, lower=True, check_finite=False)
        self._alpha_vec = cho_solve(self._cho, y_c, check_finite=False)
        log_det = 2.0 * float(np.sum(np.log(np.diag(self._cho[0]))))
        self.log_marginal_likelihood_ = float(
            -0.5 * np.dot(y_c, self._alpha_vec) - 0.5 * log_det - 0.5 * len(y_c) * np.log(2.0 * np.pi)
        )
        return self

    def predict(
        self,
        X_eval: Sequence[float] | np.ndarray,
        alpha: float = 0.05,
    ) -> GPPredictionResult:
        """Compute GP posterior mean, epistemic std, total predictive std, and intervals."""
        if self._X_train is None or self._cho is None or self._alpha_vec is None:
            raise RuntimeError("Call `.fit(...)` before `.predict(...)`.")
        X_star = self._ensure_2d(X_eval)
        K_s = compute_kernel(X_star, self._X_train, self.kernel, self.length_scale, self.output_scale)
        mean = self._y_mean + K_s @ self._alpha_vec

        # Posterior epistemic variance: k(x*, x*) - k_s^T K^{-1} k_s
        V = cho_solve(self._cho, K_s.T, check_finite=False)
        k_diag = np.full(len(X_star), self.output_scale**2, dtype=float)
        ep_var = np.maximum(k_diag - np.einsum("ij,ji->i", K_s, V), 0.0)
        ep_std = np.sqrt(ep_var)
        tot_std = np.sqrt(ep_var + self.noise_std**2)

        z = float(norm.ppf(1.0 - 0.5 * alpha))
        x_flat = np.asarray(X_eval, dtype=float)
        return GPPredictionResult(
            x_eval=x_flat,
            mean=mean,
            epistemic_std=ep_std,
            total_std=tot_std,
            conf_lower=mean - z * ep_std,
            conf_upper=mean + z * ep_std,
            pred_lower=mean - z * tot_std,
            pred_upper=mean + z * tot_std,
            alpha=alpha,
        )

    def sample_posterior(
        self,
        X_eval: Sequence[float] | np.ndarray,
        n_samples: int = 10,
        seed: int = 1717,
    ) -> np.ndarray:
        """Draw correlated function realizations from the GP posterior."""
        if self._X_train is None or self._cho is None or self._alpha_vec is None:
            raise RuntimeError("Call `.fit(...)` before `.sample_posterior(...)`.")
        X_star = self._ensure_2d(X_eval)
        K_s = compute_kernel(X_star, self._X_train, self.kernel, self.length_scale, self.output_scale)
        K_ss = compute_kernel(X_star, X_star, self.kernel, self.length_scale, self.output_scale)
        mean = self._y_mean + K_s @ self._alpha_vec
        V = cho_solve(self._cho, K_s.T, check_finite=False)
        cov = K_ss - K_s @ V
        cov = 0.5 * (cov + cov.T) + 1e-9 * np.eye(len(X_star))
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(mean, cov, size=n_samples)
