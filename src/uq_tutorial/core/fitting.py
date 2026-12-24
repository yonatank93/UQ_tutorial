"""Nonlinear least-squares fitting and landscape evaluation helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..models.base import BaseModel


@dataclass(frozen=True)
class FitResult:
    """Result of box-constrained nonlinear least-squares model fitting."""

    theta: np.ndarray
    cost: float
    residuals: np.ndarray
    jacobian: np.ndarray
    gradient_norm: float
    success: bool
    nfev: int
    equivalent_optima: tuple[np.ndarray, ...]


def fit_model(
    model: BaseModel,
    initial_guess: Sequence[float] | np.ndarray | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
    grid_seed_resolution: int = 7,
) -> FitResult:
    """Find global/local best-fit parameters minimizing C(theta) = 0.5 * ||r(theta)||^2.

    For 2-parameter models without an explicit `initial_guess`, performs a coarse
    grid search across `bounds` and refines the top seeds with trust-region
    reflective least squares (matching Model Manifold Lab's grid-seeded solver).
    """
    active_bounds = model.bounds if bounds is None else tuple(bounds)
    lower = np.array([b[0] for b in active_bounds], dtype=float)
    upper = np.array([b[1] for b in active_bounds], dtype=float)

    seeds: list[np.ndarray] = []
    if initial_guess is not None:
        seeds.append(np.clip(np.asarray(initial_guess, dtype=float), lower, upper))
    elif model.N == 2:
        g0 = np.linspace(lower[0], upper[0], grid_seed_resolution)
        g1 = np.linspace(lower[1], upper[1], grid_seed_resolution)
        candidates: list[tuple[float, np.ndarray]] = []
        for x0 in g0:
            for x1 in g1:
                pt = np.array([x0, x1], dtype=float)
                try:
                    c = model.cost(pt)
                except Exception:
                    continue
                if np.isfinite(c):
                    candidates.append((c, pt))
        candidates.sort(key=lambda item: item[0])
        seeds = [pt for _, pt in candidates[:5]]
        if not seeds:
            seeds = [0.5 * (lower + upper)]
    else:
        seeds = [0.5 * (lower + upper)]

    best_res = None
    best_cost = np.inf

    for seed in seeds:
        opt = least_squares(
            model.residual,
            seed,
            jac=model.whitened_jacobian,
            bounds=(lower, upper),
            method="trf",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=400,
        )
        if np.isfinite(opt.cost) and opt.cost < best_cost:
            best_cost = float(opt.cost)
            best_res = opt

    assert best_res is not None
    theta_hat = np.asarray(best_res.x, dtype=float)
    eq_optima: list[np.ndarray] = [theta_hat]
    if model.exchange_symmetric and model.N == 2:
        twin = np.array([theta_hat[1], theta_hat[0]], dtype=float)
        if (
            np.linalg.norm(twin - theta_hat) > 1e-4
            and np.all(twin >= lower - 1e-9)
            and np.all(twin <= upper + 1e-9)
        ):
            eq_optima.append(np.clip(twin, lower, upper))

    grad = model.cost_gradient(theta_hat)
    return FitResult(
        theta=theta_hat,
        cost=float(model.cost(theta_hat)),
        residuals=model.residual(theta_hat),
        jacobian=model.whitened_jacobian(theta_hat),
        gradient_norm=float(np.linalg.norm(grad)),
        success=bool(best_res.success),
        nfev=int(best_res.nfev),
        equivalent_optima=tuple(eq_optima),
    )


def evaluate_cost_grid(
    model: BaseModel,
    bounds: Sequence[tuple[float, float]] | None = None,
    resolution: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 2-D parameter grid (P0, P1, COST) for contour plotting."""
    if model.N != 2:
        raise ValueError("evaluate_cost_grid requires a 2-parameter model.")
    b = model.bounds if bounds is None else tuple(bounds)
    p0_lin = np.linspace(b[0][0], b[0][1], resolution)
    p1_lin = np.linspace(b[1][0], b[1][1], resolution)
    P0, P1 = np.meshgrid(p0_lin, p1_lin)
    COST = np.empty_like(P0, dtype=float)
    for i in range(resolution):
        for j in range(resolution):
            COST[i, j] = model.cost(np.array([P0[i, j], P1[i, j]], dtype=float))
    return P0, P1, COST
