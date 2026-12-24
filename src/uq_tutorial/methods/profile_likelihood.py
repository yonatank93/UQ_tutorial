"""Profile Likelihood UQ (Parameter & Prediction Profile Likelihood) and Identifiability."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import chi2

from ..core.fitting import FitResult, fit_model
from ..models.base import BaseModel
from .fim import compute_fim

IdentifiabilityStatus = Literal[
    "identifiable",
    "practically_unidentifiable",
    "structurally_unidentifiable",
]


@dataclass(frozen=True)
class ProfileResult:
    """Result of a 1-D parameter profile likelihood scan."""

    param_index: int
    theta_hat: np.ndarray
    min_cost: float
    grid: np.ndarray
    profile_cost: np.ndarray
    delta_cost: np.ndarray
    quadratic_delta_cost: np.ndarray
    nuisance_paths: np.ndarray  # shape (n_grid, N)
    threshold_delta_cost: float
    confidence: float
    ci_lower: float | None
    ci_upper: float | None
    identifiability: IdentifiabilityStatus


@dataclass(frozen=True)
class PredictionProfileResult:
    """Result of a 1-D prediction profile likelihood scan at query input t_star."""

    t_star: float
    q_hat: float
    min_cost: float
    q_grid: np.ndarray
    profile_cost: np.ndarray
    delta_cost: np.ndarray
    optimal_thetas: np.ndarray
    threshold_delta_cost: float
    confidence: float
    ci_lower: float | None
    ci_upper: float | None


def wilks_threshold(confidence: float = 0.95, df: int = 1) -> float:
    """Cost increment threshold Delta C = 0.5 * chi2_{df, confidence} via Wilks' theorem."""
    if not (0.0 < confidence < 1.0):
        raise ValueError("`confidence` must be strictly between 0 and 1.")
    return float(0.5 * chi2.ppf(confidence, df=df))


def _find_threshold_crossings(
    grid: np.ndarray,
    delta_cost: np.ndarray,
    center_val: float,
    threshold: float,
) -> tuple[float | None, float | None]:
    """Linearly interpolate left and right crossings where delta_cost == threshold."""
    center_idx = int(np.argmin(np.abs(grid - center_val)))

    ci_lower: float | None = None
    for i in range(center_idx, 0, -1):
        y_curr = delta_cost[i]
        y_prev = delta_cost[i - 1]
        if y_curr <= threshold < y_prev:
            frac = (threshold - y_curr) / max(y_prev - y_curr, 1e-15)
            ci_lower = float(grid[i] + frac * (grid[i - 1] - grid[i]))
            break

    ci_upper: float | None = None
    for i in range(center_idx, len(grid) - 1):
        y_curr = delta_cost[i]
        y_next = delta_cost[i + 1]
        if y_curr <= threshold < y_next:
            frac = (threshold - y_curr) / max(y_next - y_curr, 1e-15)
            ci_upper = float(grid[i] + frac * (grid[i + 1] - grid[i]))
            break

    return ci_lower, ci_upper


def classify_identifiability(
    delta_cost: np.ndarray,
    threshold: float,
    ci_lower: float | None,
    ci_upper: float | None,
    flat_tol: float = 1e-3,
) -> IdentifiabilityStatus:
    """Classify parameter identifiability from its profile likelihood curve (Raue et al., 2009)."""
    if float(np.nanmax(delta_cost)) < flat_tol * max(threshold, 1.0):
        return "structurally_unidentifiable"
    if ci_lower is None or ci_upper is None:
        return "practically_unidentifiable"
    return "identifiable"


def profile_likelihood_parameter(
    model: BaseModel,
    param_index: int = 0,
    grid: Sequence[float] | np.ndarray | None = None,
    n_grid: int = 61,
    confidence: float = 0.95,
    fit: FitResult | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
) -> ProfileResult:
    """Compute exact 1-D Profile Likelihood C_PL(theta_i) = min_{theta_{-i}} C(theta).

    Steps outward from the MLE in both directions using warm-started constrained
    nonlinear least squares so the nuisance trajectory smoothly tracks curved valleys.
    """
    if not (0 <= param_index < model.N):
        raise ValueError(f"param_index must be in [0, {model.N - 1}], got {param_index}.")

    active_bounds = model.bounds if bounds is None else tuple(bounds)
    mle = fit_model(model, bounds=active_bounds) if fit is None else fit
    theta_hat = mle.theta.copy()
    min_cost = float(mle.cost)

    if grid is None:
        lo, hi = active_bounds[param_index]
        # Ensure theta_hat[param_index] is included cleanly in the scan grid
        left = np.linspace(lo, theta_hat[param_index], max(n_grid // 2, 10))
        right = np.linspace(theta_hat[param_index], hi, max(n_grid - len(left) + 1, 10))
        scan = np.unique(np.concatenate([left, right]))
    else:
        scan = np.sort(np.asarray(grid, dtype=float))

    free_idx = [j for j in range(model.N) if j != param_index]
    free_lo = np.array([active_bounds[j][0] for j in free_idx], dtype=float)
    free_hi = np.array([active_bounds[j][1] for j in free_idx], dtype=float)

    n_pts = len(scan)
    prof_cost = np.empty(n_pts, dtype=float)
    nuisance_paths = np.empty((n_pts, model.N), dtype=float)

    center_idx = int(np.argmin(np.abs(scan - theta_hat[param_index])))

    def solve_at(val: float, warm_free: np.ndarray) -> tuple[float, np.ndarray]:
        if not free_idx:
            full = np.array([val], dtype=float)
            return float(model.cost(full)), full

        def res_free(u: np.ndarray) -> np.ndarray:
            full = np.empty(model.N, dtype=float)
            full[param_index] = val
            full[free_idx] = u
            return model.residual(full)

        def jac_free(u: np.ndarray) -> np.ndarray:
            full = np.empty(model.N, dtype=float)
            full[param_index] = val
            full[free_idx] = u
            return model.whitened_jacobian(full)[:, free_idx]

        seed = np.clip(warm_free, free_lo, free_hi)
        opt = least_squares(
            res_free,
            seed,
            jac=jac_free,
            bounds=(free_lo, free_hi),
            method="trf",
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
            max_nfev=250,
        )
        full = np.empty(model.N, dtype=float)
        full[param_index] = val
        full[free_idx] = opt.x
        return float(0.5 * np.dot(opt.fun, opt.fun)), full

    # Walk right from MLE
    warm = theta_hat[free_idx].copy()
    for i in range(center_idx, n_pts):
        c_val, full_th = solve_at(float(scan[i]), warm)
        prof_cost[i] = c_val
        nuisance_paths[i] = full_th
        warm = full_th[free_idx].copy()

    # Walk left from MLE
    warm = nuisance_paths[center_idx, free_idx].copy()
    for i in range(center_idx - 1, -1, -1):
        c_val, full_th = solve_at(float(scan[i]), warm)
        prof_cost[i] = c_val
        nuisance_paths[i] = full_th
        warm = full_th[free_idx].copy()

    ref_min = min(min_cost, float(np.min(prof_cost)))
    delta_cost = np.maximum(prof_cost - ref_min, 0.0)

    # Local quadratic profile approximation from marginalized FIM variance:
    # Delta C_quad(theta_i) = 0.5 * (theta_i - theta_hat_i)^2 / (I^{-1})_ii
    fim_res = compute_fim(model, theta_hat)
    marg_std = fim_res.marginal_std[param_index]
    if np.isfinite(marg_std) and marg_std > 0:
        quad_delta = 0.5 * ((scan - theta_hat[param_index]) / marg_std) ** 2
    else:
        quad_delta = np.zeros_like(scan)

    thresh = wilks_threshold(confidence=confidence, df=1)
    ci_lo, ci_hi = _find_threshold_crossings(scan, delta_cost, float(theta_hat[param_index]), thresh)
    status = classify_identifiability(delta_cost, thresh, ci_lo, ci_hi)

    return ProfileResult(
        param_index=param_index,
        theta_hat=theta_hat,
        min_cost=ref_min,
        grid=scan,
        profile_cost=prof_cost,
        delta_cost=delta_cost,
        quadratic_delta_cost=quad_delta,
        nuisance_paths=nuisance_paths,
        threshold_delta_cost=thresh,
        confidence=confidence,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        identifiability=status,
    )


def profile_likelihood_prediction(
    model: BaseModel,
    t_star: float,
    q_grid: Sequence[float] | np.ndarray | None = None,
    n_grid: int = 35,
    confidence: float = 0.95,
    fit: FitResult | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
) -> PredictionProfileResult:
    """Compute Prediction Profile Likelihood C_PPL(q) = min_{theta: f(theta; t*) = q} C(theta).

    Propagates parameter uncertainty nonlinearly to a prediction quantity of
    interest ``q = f(theta; t_star)`` (Kreutz et al., 2012), remaining well-defined
    and sharp even when individual parameters are sloppy or unidentifiable.
    """
    active_bounds = model.bounds if bounds is None else tuple(bounds)
    mle = fit_model(model, bounds=active_bounds) if fit is None else fit
    theta_hat = mle.theta.copy()
    min_cost = float(mle.cost)
    t_arr = np.array([float(t_star)], dtype=float)
    q_hat = float(model.predict(theta_hat, t_arr)[0])

    if q_grid is None:
        # Estimate scale from delta-method std (with safe fallback)
        fim_res = compute_fim(model, theta_hat)
        j_star = model.jacobian(theta_hat, t_arr)[0]
        if fim_res.status != "singular":
            pred_sd = float(np.sqrt(max(j_star @ fim_res.covariance @ j_star, 1e-6)))
        else:
            pred_sd = max(0.25 * abs(q_hat), 0.15)
        span = max(3.2 * pred_sd, 0.15)
        left = np.linspace(q_hat - span, q_hat, max(n_grid // 2, 9))
        right = np.linspace(q_hat, q_hat + span, max(n_grid - len(left) + 1, 9))
        scan = np.unique(np.concatenate([left, right]))
    else:
        scan = np.sort(np.asarray(q_grid, dtype=float))

    n_pts = len(scan)
    prof_cost = np.full(n_pts, np.nan, dtype=float)
    opt_thetas = np.empty((n_pts, model.N), dtype=float)
    center_idx = int(np.argmin(np.abs(scan - q_hat)))

    def solve_q(q_target: float, warm_theta: np.ndarray) -> tuple[float, np.ndarray]:
        constraint = {
            "type": "eq",
            "fun": lambda th: float(model.predict(th, t_arr)[0] - q_target),
            "jac": lambda th: model.jacobian(th, t_arr)[0],
        }
        res = minimize(
            model.cost,
            warm_theta,
            jac=model.cost_gradient,
            method="SLSQP",
            bounds=active_bounds,
            constraints=[constraint],
            options={"ftol": 1e-10, "maxiter": 250},
        )
        # Verify the equality constraint was met within tolerance
        err = abs(float(model.predict(res.x, t_arr)[0]) - q_target)
        if err > 1e-3:
            return float("inf"), np.asarray(res.x, dtype=float)
        return float(model.cost(res.x)), np.asarray(res.x, dtype=float)

    warm = theta_hat.copy()
    for i in range(center_idx, n_pts):
        c_val, th_val = solve_q(float(scan[i]), warm)
        prof_cost[i] = c_val
        opt_thetas[i] = th_val
        if np.isfinite(c_val):
            warm = th_val.copy()

    warm = theta_hat.copy()
    for i in range(center_idx - 1, -1, -1):
        c_val, th_val = solve_q(float(scan[i]), warm)
        prof_cost[i] = c_val
        opt_thetas[i] = th_val
        if np.isfinite(c_val):
            warm = th_val.copy()

    finite_mask = np.isfinite(prof_cost)
    ref_min = min(min_cost, float(np.min(prof_cost[finite_mask]))) if np.any(finite_mask) else min_cost
    delta_cost = np.where(finite_mask, np.maximum(prof_cost - ref_min, 0.0), np.inf)
    thresh = wilks_threshold(confidence=confidence, df=1)
    ci_lo, ci_hi = _find_threshold_crossings(scan, delta_cost, q_hat, thresh)

    return PredictionProfileResult(
        t_star=float(t_star),
        q_hat=q_hat,
        min_cost=ref_min,
        q_grid=scan,
        profile_cost=prof_cost,
        delta_cost=delta_cost,
        optimal_thetas=opt_thetas,
        threshold_delta_cost=thresh,
        confidence=confidence,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
    )
