"""MCMC convergence diagnostics: Brooks–Gelman multivariate R-hat and split R-hat."""

from __future__ import annotations

import numpy as np


def _to_walker_first(chain: np.ndarray, time_axis: int) -> np.ndarray:
    arr = np.asarray(chain, dtype=float)
    if arr.ndim != 3:
        raise ValueError("`chain` must have shape (nwalkers, nsteps, ndim) or (nsteps, nwalkers, ndim).")
    if time_axis == 0:
        return np.swapaxes(arr, 0, 1)
    if time_axis == 1:
        return arr
    raise ValueError("`time_axis` must be 0 or 1.")


def _within_cov(chain: np.ndarray) -> np.ndarray:
    m, _, nparams = chain.shape
    wm = np.empty((m, nparams, nparams), dtype=float)
    for w in range(m):
        c = np.cov(chain[w], rowvar=False, ddof=1)
        wm[w] = np.atleast_2d(c)
    return np.mean(wm, axis=0)


def _between_cov_over_n(chain: np.ndarray) -> np.ndarray:
    means = np.mean(chain, axis=1)  # (m, nparams)
    return np.atleast_2d(np.cov(means, rowvar=False, ddof=1))


def _max_generalized_eigenvalue(B_over_n: np.ndarray, W: np.ndarray) -> float:
    """Compute lambda_max(W^{-1} B/n) symmetrically for PSD matrices W and B/n."""
    # Symmetrize W and decompose W = Q diag(e) Q^T
    W_sym = 0.5 * (W + W.T)
    B_sym = 0.5 * (B_over_n + B_over_n.T)
    eigvals, eigvecs = np.linalg.eigh(W_sym)
    eps = max(1e-12, 1e-12 * float(np.max(eigvals)))
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, eps))
    W_inv_sqrt = (eigvecs * inv_sqrt[np.newaxis, :]) @ eigvecs.T
    M = W_inv_sqrt @ B_sym @ W_inv_sqrt
    M = 0.5 * (M + M.T)
    gen_eigs = np.linalg.eigvalsh(M)
    return float(max(0.0, np.max(gen_eigs)))


def rhat(
    chain: np.ndarray,
    time_axis: int = 1,
    return_WB: bool = False,
) -> float | tuple[float, np.ndarray, np.ndarray]:
    """Compute multivariate Potential Scale Reduction Factor R^p (Brooks & Gelman, 1998).

    Note: ``R^p`` is a variance-ratio statistic (``sqrt(R^p)`` is the scale ratio).
    Values near 1.0 (typically ``< 1.05`` or ``< 1.1``) indicate well-mixed chains.

    Parameters
    ----------
    chain : np.ndarray
        MCMC chains with shape ``(nwalkers, nsteps, ndim)`` when ``time_axis=1``.
    time_axis : int, optional
        Axis along which iterations are stored (0 or 1).
    return_WB : bool, optional
        If True, returns ``(r_hat_p, W, B_over_n)``.
    """
    arr = _to_walker_first(chain, time_axis)
    m, n, _ = arr.shape
    if m < 2 or n < 2:
        raise ValueError("Need at least 2 chains and 2 steps to compute R-hat.")

    W = _within_cov(arr)
    B_over_n = _between_cov_over_n(arr)
    lambda1 = _max_generalized_eigenvalue(B_over_n, W)
    r_val = float((n - 1.0) / n + ((m + 1.0) / m) * lambda1)
    if return_WB:
        return r_val, W, B_over_n
    return r_val


def split_rhat(chain: np.ndarray, time_axis: int = 1) -> np.ndarray:
    """Compute per-parameter split-R-hat (Gelman et al., 2013; Vehtari et al., 2021).

    Splits each chain into first and second halves to detect non-stationarity
    (drift) even within a single mode. Returns array of shape ``(ndim,)``.
    """
    arr = _to_walker_first(chain, time_axis)
    m, n, ndim = arr.shape
    half = n // 2
    if half < 2:
        raise ValueError("Need at least 4 steps per chain to compute split-R-hat.")
    # Build 2*m split chains of length `half`
    split = np.concatenate([arr[:, :half, :], arr[:, half : 2 * half, :]], axis=0)
    chain_means = np.mean(split, axis=1)  # (2m, ndim)
    chain_vars = np.var(split, axis=1, ddof=1)  # (2m, ndim)
    W = np.mean(chain_vars, axis=0)
    B_over_n = np.var(chain_means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / half) * W + B_over_n
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sqrt(np.where(W > 0, var_hat / W, 1.0))
    return np.maximum(1.0, r)
