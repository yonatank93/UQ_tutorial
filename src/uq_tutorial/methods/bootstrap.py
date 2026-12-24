"""Resampling and Bootstrapping UQ: Parametric, Residual, and Pairs Bootstrap."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..core.fitting import FitResult, fit_model
from ..models.base import BaseModel

BootstrapKind = Literal["parametric", "residual", "pairs"]
IntervalMethod = Literal["percentile", "basic"]


@dataclass(frozen=True)
class BootstrapResult:
    """Ensemble output of a bootstrap UQ run."""

    kind: BootstrapKind
    theta_hat: np.ndarray
    theta_samples: np.ndarray  # (n_success, N)
    n_requested: int
    n_failed: int
    param_mean: np.ndarray
    param_std: np.ndarray
    param_ci_lower: np.ndarray
    param_ci_upper: np.ndarray
    t_eval: np.ndarray | None = None
    pred_samples: np.ndarray | None = None  # (n_success, len(t_eval))
    pred_mean: np.ndarray | None = None
    pred_std: np.ndarray | None = None
    pred_ci_lower: np.ndarray | None = None
    pred_ci_upper: np.ndarray | None = None
    alpha: float = 0.05


def bootstrap_intervals(
    samples: np.ndarray,
    theta_hat: np.ndarray | None = None,
    alpha: float = 0.05,
    method: IntervalMethod = "percentile",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (1 - alpha) percentile or basic (pivotal) bootstrap intervals along axis 0."""
    q_lo = np.quantile(samples, 0.5 * alpha, axis=0)
    q_hi = np.quantile(samples, 1.0 - 0.5 * alpha, axis=0)
    if method == "percentile":
        return q_lo, q_hi
    if method == "basic":
        if theta_hat is None:
            raise ValueError("`theta_hat` is required for basic (pivotal) bootstrap intervals.")
        return 2.0 * theta_hat - q_hi, 2.0 * theta_hat - q_lo
    raise ValueError(f"Unknown interval method {method!r}; choose 'percentile' or 'basic'.")


def _run_bootstrap(
    model: BaseModel,
    kind: BootstrapKind,
    n_boot: int,
    fit: FitResult | None,
    seed: int,
    t_eval: Sequence[float] | np.ndarray | None,
    alpha: float,
    interval_method: IntervalMethod,
) -> BootstrapResult:
    mle = fit_model(model) if fit is None else fit
    theta_hat = mle.theta.copy()
    y_hat = model.predict(theta_hat)
    raw_residuals = model.data - y_hat
    # Center and apply degrees-of-freedom correction sqrt(M / (M - N)) for residual bootstrap
    dof_scale = np.sqrt(model.M / max(model.M - model.N, 1))
    adj_residuals = (raw_residuals - np.mean(raw_residuals)) * dof_scale

    rng = np.random.default_rng(seed)
    theta_list: list[np.ndarray] = []
    n_failed = 0

    for _ in range(n_boot):
        if kind == "parametric":
            y_star = y_hat + rng.normal(0.0, model.data_error)
            boot_model = model.with_data(y_star)
        elif kind == "residual":
            idx = rng.integers(0, model.M, size=model.M)
            y_star = y_hat + adj_residuals[idx]
            boot_model = model.with_data(y_star)
        elif kind == "pairs":
            idx = rng.integers(0, model.M, size=model.M)
            boot_model = model.with_data(
                data=model.data[idx],
                data_error=model.data_error[idx],
                t=model.t[idx],
            )
        else:
            raise ValueError(f"Unknown bootstrap kind {kind!r}.")

        try:
            res = fit_model(boot_model, initial_guess=theta_hat)
            if np.all(np.isfinite(res.theta)):
                theta_list.append(res.theta)
            else:
                n_failed += 1
        except Exception:
            n_failed += 1

    if not theta_list:
        raise RuntimeError("All bootstrap refits failed.")

    samples = np.asarray(theta_list, dtype=float)
    ci_lo, ci_hi = bootstrap_intervals(samples, theta_hat=theta_hat, alpha=alpha, method=interval_method)

    t_arr = None
    pred_samples = pred_mean = pred_std = pred_lo = pred_hi = None
    if t_eval is not None:
        t_arr = np.asarray(t_eval, dtype=float)
        pred_samples = np.array([model.predict(th, t_arr) for th in samples], dtype=float)
        pred_mean = np.mean(pred_samples, axis=0)
        pred_std = np.std(pred_samples, axis=0, ddof=1)
        pred_hat = model.predict(theta_hat, t_arr)
        pred_lo, pred_hi = bootstrap_intervals(
            pred_samples, theta_hat=pred_hat, alpha=alpha, method=interval_method
        )

    return BootstrapResult(
        kind=kind,
        theta_hat=theta_hat,
        theta_samples=samples,
        n_requested=n_boot,
        n_failed=n_failed,
        param_mean=np.mean(samples, axis=0),
        param_std=np.std(samples, axis=0, ddof=1),
        param_ci_lower=ci_lo,
        param_ci_upper=ci_hi,
        t_eval=t_arr,
        pred_samples=pred_samples,
        pred_mean=pred_mean,
        pred_std=pred_std,
        pred_ci_lower=pred_lo,
        pred_ci_upper=pred_hi,
        alpha=alpha,
    )


def parametric_bootstrap(
    model: BaseModel,
    n_boot: int = 200,
    fit: FitResult | None = None,
    seed: int = 1717,
    t_eval: Sequence[float] | np.ndarray | None = None,
    alpha: float = 0.05,
    interval_method: IntervalMethod = "percentile",
) -> BootstrapResult:
    """Parametric bootstrap: sample synthetic Gaussian data around f(theta_hat; t)."""
    return _run_bootstrap(model, "parametric", n_boot, fit, seed, t_eval, alpha, interval_method)


def residual_bootstrap(
    model: BaseModel,
    n_boot: int = 200,
    fit: FitResult | None = None,
    seed: int = 1717,
    t_eval: Sequence[float] | np.ndarray | None = None,
    alpha: float = 0.05,
    interval_method: IntervalMethod = "percentile",
) -> BootstrapResult:
    """Nonparametric residual bootstrap: resample centered residuals with replacement."""
    return _run_bootstrap(model, "residual", n_boot, fit, seed, t_eval, alpha, interval_method)


def pairs_bootstrap(
    model: BaseModel,
    n_boot: int = 200,
    fit: FitResult | None = None,
    seed: int = 1717,
    t_eval: Sequence[float] | np.ndarray | None = None,
    alpha: float = 0.05,
    interval_method: IntervalMethod = "percentile",
) -> BootstrapResult:
    """Nonparametric pairs/case bootstrap: resample (t_m, y_m, sigma_m) triples with replacement."""
    return _run_bootstrap(model, "pairs", n_boot, fit, seed, t_eval, alpha, interval_method)
