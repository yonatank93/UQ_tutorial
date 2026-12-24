"""Bayesian MCMC sampling: Metropolis–Hastings, Affine-Invariant Ensemble, HMC,
Parallel Tempering, and Tempered Posteriors for Model Inadequacy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..core.fitting import fit_model
from ..diagnostics.autocorrelation import effective_sample_size, integrated_autocorr_time
from ..diagnostics.convergence import rhat, split_rhat
from ..diagnostics.equilibration import mser
from ..models.base import BaseModel


@dataclass(frozen=True)
class MCMCResult:
    """Output of a multi-chain MCMC run (chains shape: nwalkers x nsteps x ndim)."""

    sampler: str
    chains: np.ndarray
    log_prob: np.ndarray
    acceptance_fraction: np.ndarray


@dataclass(frozen=True)
class ParallelTemperingResult:
    """Output of a parallel tempering MCMC run (chains shape: ntemps x nwalkers x nsteps x ndim)."""

    betas: np.ndarray
    temperatures: np.ndarray
    chains: np.ndarray
    acceptance_fraction: np.ndarray
    swap_acceptance: np.ndarray


@dataclass(frozen=True)
class MCMCPostProcessResult:
    """Post-processed independent MCMC samples with full diagnostics."""

    burnin: int
    autocorr_time: np.ndarray
    thin: int
    ess: np.ndarray
    rhat_multivariate: float
    rhat_split: np.ndarray
    samples_3d: np.ndarray
    samples_flat: np.ndarray
    mean: np.ndarray
    std: np.ndarray


def metropolis_hastings(
    log_prob_fn: Callable[[np.ndarray], float],
    initial_positions: np.ndarray,
    n_steps: int,
    proposal_scale: float | np.ndarray = 0.15,
    seed: int = 1717,
) -> MCMCResult:
    """Multi-chain Random-Walk Metropolis–Hastings with Gaussian proposals."""
    p0 = np.asarray(initial_positions, dtype=float)
    if p0.ndim != 2:
        raise ValueError("`initial_positions` must have shape (nwalkers, ndim).")
    nwalkers, ndim = p0.shape
    scale = np.broadcast_to(np.asarray(proposal_scale, dtype=float), (ndim,))
    rng = np.random.default_rng(seed)

    chains = np.empty((nwalkers, n_steps, ndim), dtype=float)
    log_probs = np.empty((nwalkers, n_steps), dtype=float)
    accepted = np.zeros(nwalkers, dtype=int)

    curr = p0.copy()
    curr_lp = np.array([float(log_prob_fn(curr[w])) for w in range(nwalkers)], dtype=float)

    for step in range(n_steps):
        proposals = curr + rng.normal(0.0, scale, size=(nwalkers, ndim))
        for w in range(nwalkers):
            prop_lp = float(log_prob_fn(proposals[w]))
            if np.isfinite(prop_lp) and np.log(rng.random()) < (prop_lp - curr_lp[w]):
                curr[w] = proposals[w]
                curr_lp[w] = prop_lp
                accepted[w] += 1
        chains[:, step, :] = curr
        log_probs[:, step] = curr_lp

    return MCMCResult(
        sampler="metropolis_hastings",
        chains=chains,
        log_prob=log_probs,
        acceptance_fraction=accepted / max(n_steps, 1),
    )


def ensemble_mcmc(
    log_prob_fn: Callable[[np.ndarray], float],
    initial_positions: np.ndarray,
    n_steps: int,
    a: float = 2.0,
    seed: int = 1717,
    use_emcee: bool = False,
) -> MCMCResult:
    """Affine-invariant Ensemble MCMC via Goodman–Weare (2010) stretch moves.

    Uses a self-contained vectorized red-black Goodman–Weare stretch sampler by
    default (fast, deterministic with ``seed``), or delegates to ``emcee`` when
    ``use_emcee=True`` and ``emcee`` is installed.
    """
    p0 = np.asarray(initial_positions, dtype=float)
    if p0.ndim != 2:
        raise ValueError("`initial_positions` must have shape (nwalkers, ndim).")
    nwalkers, ndim = p0.shape
    if nwalkers < 2 * ndim or nwalkers % 2 != 0:
        raise ValueError("`nwalkers` should be an even integer >= 2 * ndim.")

    if use_emcee:
        import emcee

        rng_state = np.random.default_rng(seed)
        np.random.seed(int(rng_state.integers(0, 2**31 - 1)))
        sampler = emcee.EnsembleSampler(
            nwalkers=nwalkers,
            ndim=ndim,
            log_prob_fn=log_prob_fn,
            moves=emcee.moves.StretchMove(a=a),
        )
        sampler.run_mcmc(p0, n_steps, progress=False)
        chains = np.swapaxes(sampler.get_chain(), 0, 1)
        lps = np.swapaxes(sampler.get_log_prob(), 0, 1)
        return MCMCResult(
            sampler="emcee_stretch",
            chains=chains,
            log_prob=lps,
            acceptance_fraction=np.asarray(sampler.acceptance_fraction, dtype=float),
        )

    rng = np.random.default_rng(seed)
    half = nwalkers // 2
    chains = np.empty((nwalkers, n_steps, ndim), dtype=float)
    log_probs = np.empty((nwalkers, n_steps), dtype=float)
    accepted = np.zeros(nwalkers, dtype=int)

    curr = p0.copy()
    curr_lp = np.array([float(log_prob_fn(curr[w])) for w in range(nwalkers)], dtype=float)

    for step in range(n_steps):
        for group_idx, comp_idx in ((range(0, half), range(half, nwalkers)), (range(half, nwalkers), range(0, half))):
            comp_arr = np.fromiter(comp_idx, dtype=int)
            for w in group_idx:
                partner = int(comp_arr[rng.integers(0, len(comp_arr))])
                # Sample z from g(z) propto 1/sqrt(z) on [1/a, a]
                u = rng.random()
                z = ((a - 1.0) * u + 1.0) ** 2 / a
                prop = curr[partner] + z * (curr[w] - curr[partner])
                prop_lp = float(log_prob_fn(prop))
                log_accept = (ndim - 1) * np.log(z) + prop_lp - curr_lp[w]
                if np.isfinite(prop_lp) and np.log(rng.random()) < log_accept:
                    curr[w] = prop
                    curr_lp[w] = prop_lp
                    accepted[w] += 1
        chains[:, step, :] = curr
        log_probs[:, step] = curr_lp

    return MCMCResult(
        sampler="affine_invariant_stretch",
        chains=chains,
        log_prob=log_probs,
        acceptance_fraction=accepted / max(n_steps, 1),
    )


def hamiltonian_monte_carlo(
    log_prob_fn: Callable[[np.ndarray], float],
    grad_log_prob_fn: Callable[[np.ndarray], np.ndarray],
    initial_positions: np.ndarray,
    n_steps: int,
    step_size: float = 0.05,
    n_leapfrog: int = 10,
    mass_diag: np.ndarray | None = None,
    seed: int = 1717,
) -> MCMCResult:
    """Multi-chain Hamiltonian Monte Carlo (HMC) with symplectic leapfrog integration.

    Simulates Hamiltonian dynamics on potential energy ``U(q) = -log_prob(q)``
    with Gaussian kinetic energy ``K(p) = 0.5 * p^T M^{-1} p``, followed by a
    Metropolis correction for discretization error.
    """
    p0 = np.asarray(initial_positions, dtype=float)
    if p0.ndim != 2:
        raise ValueError("`initial_positions` must have shape (nwalkers, ndim).")
    nwalkers, ndim = p0.shape
    m_diag = np.ones(ndim, dtype=float) if mass_diag is None else np.asarray(mass_diag, dtype=float)
    inv_m = 1.0 / m_diag
    sqrt_m = np.sqrt(m_diag)
    rng = np.random.default_rng(seed)

    chains = np.empty((nwalkers, n_steps, ndim), dtype=float)
    log_probs = np.empty((nwalkers, n_steps), dtype=float)
    accepted = np.zeros(nwalkers, dtype=int)

    curr_q = p0.copy()
    curr_lp = np.array([float(log_prob_fn(curr_q[w])) for w in range(nwalkers)], dtype=float)

    for step in range(n_steps):
        for w in range(nwalkers):
            q = curr_q[w].copy()
            p = rng.normal(0.0, sqrt_m, size=ndim)
            curr_K = 0.5 * float(np.sum((p**2) * inv_m))
            curr_U = -curr_lp[w]

            # Symplectic leapfrog integration
            valid = True
            grad_lp = np.asarray(grad_log_prob_fn(q), dtype=float)
            if not np.all(np.isfinite(grad_lp)):
                valid = False
            else:
                p = p + 0.5 * step_size * grad_lp
                for lf in range(n_leapfrog):
                    q = q + step_size * (p * inv_m)
                    lp_check = float(log_prob_fn(q))
                    if not np.isfinite(lp_check):
                        valid = False
                        break
                    grad_lp = np.asarray(grad_log_prob_fn(q), dtype=float)
                    if not np.all(np.isfinite(grad_lp)):
                        valid = False
                        break
                    if lf < n_leapfrog - 1:
                        p = p + step_size * grad_lp
                    else:
                        p = p + 0.5 * step_size * grad_lp

            if valid:
                prop_lp = float(log_prob_fn(q))
                prop_U = -prop_lp
                prop_K = 0.5 * float(np.sum((p**2) * inv_m))
                log_accept = (curr_U + curr_K) - (prop_U + prop_K)
                if np.isfinite(log_accept) and np.log(rng.random()) < log_accept:
                    curr_q[w] = q
                    curr_lp[w] = prop_lp
                    accepted[w] += 1

        chains[:, step, :] = curr_q
        log_probs[:, step] = curr_lp

    return MCMCResult(
        sampler="hmc",
        chains=chains,
        log_prob=log_probs,
        acceptance_fraction=accepted / max(n_steps, 1),
    )


def parallel_tempering_mcmc(
    log_like_fn: Callable[[np.ndarray], float],
    log_prior_fn: Callable[[np.ndarray], float],
    betas: np.ndarray,
    initial_positions: np.ndarray,
    n_steps: int,
    a: float = 2.0,
    swap_every: int = 5,
    seed: int = 1717,
) -> ParallelTemperingResult:
    """Parallel Tempering Ensemble MCMC sampling P_beta(theta | y) propto L(theta)^beta * pi(theta).

    Uses Goodman–Weare stretch updates within each temperature ladder rung and
    Metropolis replica-exchange swaps between adjacent rungs every ``swap_every`` steps.
    """
    betas_arr = np.asarray(betas, dtype=float)
    p0 = np.asarray(initial_positions, dtype=float)
    if p0.ndim != 3:
        raise ValueError("`initial_positions` must have shape (ntemps, nwalkers, ndim).")
    ntemps, nwalkers, ndim = p0.shape
    if len(betas_arr) != ntemps:
        raise ValueError("`len(betas)` must equal `initial_positions.shape[0]`.")
    if nwalkers < 2 * ndim or nwalkers % 2 != 0:
        raise ValueError("`nwalkers` should be an even integer >= 2 * ndim.")

    rng = np.random.default_rng(seed)
    half = nwalkers // 2

    chains = np.empty((ntemps, nwalkers, n_steps, ndim), dtype=float)
    accepted = np.zeros((ntemps, nwalkers), dtype=int)
    swap_attempts = np.zeros(max(ntemps - 1, 1), dtype=int)
    swap_accepts = np.zeros(max(ntemps - 1, 1), dtype=int)

    curr = p0.copy()
    curr_ll = np.empty((ntemps, nwalkers), dtype=float)
    curr_lp = np.empty((ntemps, nwalkers), dtype=float)
    for t_idx in range(ntemps):
        for w in range(nwalkers):
            curr_ll[t_idx, w] = float(log_like_fn(curr[t_idx, w]))
            curr_lp[t_idx, w] = float(log_prior_fn(curr[t_idx, w]))

    for step in range(n_steps):
        # Within-temperature stretch moves
        for t_idx in range(ntemps):
            beta = betas_arr[t_idx]
            for group_idx, comp_idx in ((range(0, half), range(half, nwalkers)), (range(half, nwalkers), range(0, half))):
                comp_arr = np.fromiter(comp_idx, dtype=int)
                for w in group_idx:
                    partner = int(comp_arr[rng.integers(0, len(comp_arr))])
                    u = rng.random()
                    z = ((a - 1.0) * u + 1.0) ** 2 / a
                    prop = curr[t_idx, partner] + z * (curr[t_idx, w] - curr[t_idx, partner])
                    prop_lp = float(log_prior_fn(prop))
                    if not np.isfinite(prop_lp):
                        continue
                    prop_ll = float(log_like_fn(prop))
                    if not np.isfinite(prop_ll):
                        continue
                    curr_post = beta * curr_ll[t_idx, w] + curr_lp[t_idx, w]
                    prop_post = beta * prop_ll + prop_lp
                    log_acc = (ndim - 1) * np.log(z) + prop_post - curr_post
                    if np.log(rng.random()) < log_acc:
                        curr[t_idx, w] = prop
                        curr_ll[t_idx, w] = prop_ll
                        curr_lp[t_idx, w] = prop_lp
                        accepted[t_idx, w] += 1

        # Adjacent replica-exchange swaps
        if ntemps > 1 and (step + 1) % max(swap_every, 1) == 0:
            for t_idx in range(ntemps - 1):
                dbeta = betas_arr[t_idx] - betas_arr[t_idx + 1]
                perm = rng.permutation(nwalkers)
                for w_i in range(nwalkers):
                    w_j = int(perm[w_i])
                    swap_attempts[t_idx] += 1
                    log_r = dbeta * (curr_ll[t_idx + 1, w_j] - curr_ll[t_idx, w_i])
                    if np.log(rng.random()) < log_r:
                        tmp_pos = curr[t_idx, w_i].copy()
                        curr[t_idx, w_i] = curr[t_idx + 1, w_j]
                        curr[t_idx + 1, w_j] = tmp_pos
                        curr_ll[t_idx, w_i], curr_ll[t_idx + 1, w_j] = curr_ll[t_idx + 1, w_j], curr_ll[t_idx, w_i]
                        curr_lp[t_idx, w_i], curr_lp[t_idx + 1, w_j] = curr_lp[t_idx + 1, w_j], curr_lp[t_idx, w_i]
                        swap_accepts[t_idx] += 1

        chains[:, :, step, :] = curr

    swap_rates = swap_accepts / np.maximum(swap_attempts, 1)
    return ParallelTemperingResult(
        betas=betas_arr,
        temperatures=1.0 / betas_arr,
        chains=chains,
        acceptance_fraction=accepted / max(n_steps, 1),
        swap_acceptance=swap_rates if ntemps > 1 else np.array([], dtype=float),
    )


def estimate_inadequacy_temperature(
    model: BaseModel,
    theta_hat: np.ndarray | None = None,
    method: Literal["chi2_dof", "sethna"] = "chi2_dof",
) -> float:
    """Estimate effective sampling temperature T* >= 1 to account for model inadequacy.

    When a model is misspecified (systematic residual discrepancy beyond reported
    measurement error ``sigma``), standard ``T = 1`` Bayesian inference becomes
    severely overconfident. Tempering the likelihood ``L(theta)^{1/T*}`` inflates
    the posterior to reflect actual residual mismatch:
      - ``'chi2_dof'``: reduced chi-squared ``T* = max(1, 2 * C(theta_hat) / max(M - N, 1))``
      - ``'sethna'``:   sloppy-model natural temperature ``T* = max(1, 2 * C(theta_hat) / N)``
                        (Frederiksen et al., 2004; Sethna & Transtrum).
    """
    th = fit_model(model).theta if theta_hat is None else np.asarray(theta_hat, dtype=float)
    chi2_val = 2.0 * model.cost(th)
    if method == "chi2_dof":
        denom = max(model.M - model.N, 1)
    elif method == "sethna":
        denom = max(model.N, 1)
    else:
        raise ValueError(f"Unknown method {method!r}; choose 'chi2_dof' or 'sethna'.")
    return float(max(1.0, chi2_val / denom))


def postprocess_mcmc(
    chains: np.ndarray,
    burnin: int | None = None,
    thin: int | None = None,
    decorrelate: bool = True,
) -> MCMCPostProcessResult:
    """Run full post-processing pipeline: MSER burn-in -> autocorr thinning -> R-hat & ESS."""
    arr = np.asarray(chains, dtype=float)
    nwalkers, nsteps, ndim = arr.shape

    if burnin is None:
        mser_vals = [
            int(mser(arr[w, :, d], dstep=max(1, nsteps // 200)))
            for w in range(nwalkers)
            for d in range(ndim)
        ]
        burn = int(min(max(mser_vals), nsteps // 2))
    else:
        burn = int(burnin)

    trimmed = arr[:, burn:, :]
    tau = integrated_autocorr_time(trimmed, time_axis=1, decorrelate=decorrelate)
    ess = effective_sample_size(trimmed, time_axis=1, decorrelate=decorrelate)
    step_thin = max(1, int(np.ceil(np.max(tau)))) if thin is None else max(1, int(thin))

    thinned = trimmed[:, ::step_thin, :]
    if thinned.shape[1] < 4:
        thinned = trimmed[:, :: max(1, trimmed.shape[1] // 20), :]

    r_multi = float(rhat(thinned, time_axis=1))
    r_split = split_rhat(thinned, time_axis=1)
    flat = thinned.reshape((-1, ndim))

    return MCMCPostProcessResult(
        burnin=burn,
        autocorr_time=tau,
        thin=step_thin,
        ess=ess,
        rhat_multivariate=r_multi,
        rhat_split=r_split,
        samples_3d=thinned,
        samples_flat=flat,
        mean=np.mean(flat, axis=0),
        std=np.std(flat, axis=0, ddof=1),
    )
