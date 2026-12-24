"""Local analytical UQ methods: Fisher Information, Delta Method, and Laplace Approximation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from ..core.fitting import fit_model
from ..models.base import BaseModel

ConditioningStatus = Literal["well-conditioned", "ill-conditioned", "singular"]


@dataclass(frozen=True)
class FIMResult:
    """Spectral and covariance summary of the Fisher Information Matrix at theta."""

    theta: np.ndarray
    fim: np.ndarray
    covariance: np.ndarray
    eigenvalues: np.ndarray  # descending: lambda_1 >= lambda_2 >= ...
    eigenvectors: np.ndarray  # columns correspond to eigenvalues
    condition_number: float
    status: ConditioningStatus
    conditional_std: np.ndarray  # 1 / sqrt(I_ii)
    marginal_std: np.ndarray  # sqrt((I^{-1})_ii)


@dataclass(frozen=True)
class DeltaPredictionResult:
    """Linearized forward uncertainty propagation (Delta Method) to predictions."""

    t_eval: np.ndarray
    mean: np.ndarray
    epistemic_std: np.ndarray
    total_std: np.ndarray
    conf_lower: np.ndarray
    conf_upper: np.ndarray
    pred_lower: np.ndarray
    pred_upper: np.ndarray
    alpha: float


@dataclass(frozen=True)
class LaplaceResult:
    """Bayesian Laplace approximation around the Maximum A Posteriori (MAP) estimate."""

    theta_map: np.ndarray
    fim_at_map: np.ndarray
    prior_precision: np.ndarray
    posterior_precision: np.ndarray
    posterior_cov: np.ndarray
    marginal_std: np.ndarray
    log_posterior_at_map: float
    success: bool


def compute_fim(
    model: BaseModel,
    theta: Sequence[float] | np.ndarray,
    singular_tol: float = 1e-10,
) -> FIMResult:
    """Compute FIM, descending eigendecomposition, covariance, and local widths."""
    th = np.asarray(theta, dtype=float)
    fim_mat = model.fisher_information(th)
    fim_mat = 0.5 * (fim_mat + fim_mat.T)

    raw_vals, raw_vecs = np.linalg.eigh(fim_mat)
    order = np.argsort(raw_vals)[::-1]
    eigvals = np.maximum(raw_vals[order], 0.0)
    eigvecs = raw_vecs[:, order]

    lam_max = float(eigvals[0]) if len(eigvals) > 0 else 0.0
    lam_min = float(eigvals[-1]) if len(eigvals) > 0 else 0.0
    cutoff = max(singular_tol, singular_tol * lam_max)

    if lam_max <= singular_tol or lam_min <= cutoff:
        status: ConditioningStatus = "singular"
        kappa = float("inf")
    else:
        kappa = lam_max / lam_min
        status = "ill-conditioned" if kappa > 1e4 else "well-conditioned"

    # Spectral pseudoinverse for numerical safety on singular/fold points
    inv_vals = np.where(eigvals > cutoff, 1.0 / np.maximum(eigvals, cutoff), 0.0)
    cov = (eigvecs * inv_vals[np.newaxis, :]) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)

    diag_fim = np.diag(fim_mat)
    cond_std = np.where(diag_fim > cutoff, 1.0 / np.sqrt(np.maximum(diag_fim, cutoff)), np.inf)
    if status == "singular":
        marg_std = np.full(model.N, np.inf, dtype=float)
    else:
        marg_std = np.sqrt(np.maximum(np.diag(cov), 0.0))

    return FIMResult(
        theta=th,
        fim=fim_mat,
        covariance=cov,
        eigenvalues=eigvals,
        eigenvectors=eigvecs,
        condition_number=kappa,
        status=status,
        conditional_std=cond_std,
        marginal_std=marg_std,
    )


def fim_ellipse_points(
    theta: Sequence[float] | np.ndarray,
    fim: np.ndarray,
    delta_c: float = 0.5,
    n_points: int = 200,
    singular_tol: float = 1e-10,
) -> np.ndarray:
    """Return 2-D points along the quadratic level set 0.5 * dtheta^T I dtheta = delta_c.

    For ``delta_c = 0.5``, this is the 1-sigma ellipse (``dtheta^T I dtheta = 1``).
    For a 2-D 95% joint confidence ellipse, use ``delta_c = 0.5 * chi2.ppf(0.95, df=2)``.
    """
    th = np.asarray(theta, dtype=float)
    if th.shape != (2,) or fim.shape != (2, 2):
        raise ValueError("fim_ellipse_points requires a 2-parameter vector and 2x2 FIM.")
    fim_sym = 0.5 * (fim + fim.T)
    vals, vecs = np.linalg.eigh(fim_sym)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 0.0)
    vecs = vecs[:, order]

    if vals[1] <= max(singular_tol, singular_tol * vals[0]):
        return np.empty((0, 2), dtype=float)

    angles = np.linspace(0.0, 2.0 * np.pi, n_points)
    a1 = np.sqrt(2.0 * delta_c / vals[0])
    a2 = np.sqrt(2.0 * delta_c / vals[1])
    local = np.column_stack([a1 * np.cos(angles), a2 * np.sin(angles)])
    return th[np.newaxis, :] + local @ vecs.T


def delta_method_predictions(
    model: BaseModel,
    theta: Sequence[float] | np.ndarray,
    cov: np.ndarray,
    t_eval: Sequence[float] | np.ndarray,
    sigma_obs: float | Sequence[float] | np.ndarray | None = None,
    alpha: float = 0.05,
) -> DeltaPredictionResult:
    """Propagate parameter covariance forward to predictions via first-order Taylor expansion.

    Epistemic (parameter) variance:  ``Var_ep(t*) = J(t*) @ cov @ J(t*)^T``
    Total predictive variance:       ``Var_tot(t*) = Var_ep(t*) + sigma_obs(t*)^2``
    """
    t_arr = np.asarray(t_eval, dtype=float)
    th = np.asarray(theta, dtype=float)
    mean = model.predict(th, t_arr)
    J_eval = model.jacobian(th, t_arr)  # (len(t_eval), N)
    ep_var = np.maximum(np.einsum("ij,jk,ik->i", J_eval, cov, J_eval), 0.0)
    ep_std = np.sqrt(ep_var)

    if sigma_obs is None:
        obs_var = np.zeros_like(ep_var)
    elif np.ndim(sigma_obs) == 0:
        obs_var = np.full_like(ep_var, float(sigma_obs) ** 2)
    else:
        obs_var = np.asarray(sigma_obs, dtype=float) ** 2

    tot_std = np.sqrt(ep_var + obs_var)
    z = float(norm.ppf(1.0 - 0.5 * alpha))

    return DeltaPredictionResult(
        t_eval=t_arr,
        mean=mean,
        epistemic_std=ep_std,
        total_std=tot_std,
        conf_lower=mean - z * ep_std,
        conf_upper=mean + z * ep_std,
        pred_lower=mean - z * tot_std,
        pred_upper=mean + z * tot_std,
        alpha=alpha,
    )


def laplace_approximation(
    model: BaseModel,
    prior_mean: Sequence[float] | np.ndarray,
    prior_cov: np.ndarray,
    initial_guess: Sequence[float] | np.ndarray | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
) -> LaplaceResult:
    """Gaussian Laplace approximation to the Bayesian posterior around theta_MAP.

    Minimizes the negative log-posterior:
        ``U(theta) = C(theta) + 0.5 * (theta - mu_0)^T Sigma_0^{-1} (theta - mu_0)``
    and approximates the posterior covariance by the Gauss–Newton Hessian inverse:
        ``Sigma_post = (I(theta_MAP) + Sigma_0^{-1})^{-1}``.
    """
    mu0 = np.asarray(prior_mean, dtype=float)
    Sigma0 = np.asarray(prior_cov, dtype=float)
    if mu0.shape != (model.N,) or Sigma0.shape != (model.N, model.N):
        raise ValueError("prior_mean and prior_cov shapes must match model.N.")
    P0 = np.linalg.inv(0.5 * (Sigma0 + Sigma0.T))

    active_bounds = model.bounds if bounds is None else tuple(bounds)
    if initial_guess is None:
        mle = fit_model(model, bounds=active_bounds)
        x0 = mle.theta
    else:
        x0 = np.asarray(initial_guess, dtype=float)

    def neg_log_post(theta: np.ndarray) -> float:
        diff = theta - mu0
        return float(model.cost(theta) + 0.5 * diff @ P0 @ diff)

    def grad_neg_log_post(theta: np.ndarray) -> np.ndarray:
        return model.cost_gradient(theta) + P0 @ (theta - mu0)

    res = minimize(
        neg_log_post,
        x0,
        jac=grad_neg_log_post,
        method="L-BFGS-B",
        bounds=active_bounds,
        options={"ftol": 1e-13, "gtol": 1e-10},
    )
    theta_map = np.asarray(res.x, dtype=float)
    fim_map = model.fisher_information(theta_map)
    post_prec = 0.5 * ((fim_map + P0) + (fim_map + P0).T)
    post_cov = np.linalg.inv(post_prec)
    post_cov = 0.5 * (post_cov + post_cov.T)

    return LaplaceResult(
        theta_map=theta_map,
        fim_at_map=fim_map,
        prior_precision=P0,
        posterior_precision=post_prec,
        posterior_cov=post_cov,
        marginal_std=np.sqrt(np.maximum(np.diag(post_cov), 0.0)),
        log_posterior_at_map=-float(res.fun),
        success=bool(res.success),
    )
