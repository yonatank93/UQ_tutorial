"""Autocorrelation time and Effective Sample Size (ESS) diagnostics for MCMC."""

from __future__ import annotations

import numpy as np


def decorrelate_chains(chains: np.ndarray) -> np.ndarray:
    """Shift and rotate multi-walker chains into covariance eigenbasis.

    Parameters
    ----------
    chains : np.ndarray of shape (nsteps, nwalkers, ndim)
        Multi-walker chain array with time along axis 0.
    """
    arr = np.asarray(chains, dtype=float)
    _, _, ndim = arr.shape
    combined = arr.reshape((-1, ndim))
    mean = np.mean(combined, axis=0)
    shifted = arr - mean
    cov = np.cov(combined, rowvar=False)
    if ndim == 1:
        return shifted
    _, eigvecs = np.linalg.eigh(cov)
    return shifted @ eigvecs


def autocorr_function_1d(x: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Compute the 1-D autocorrelation function via zero-padded FFT."""
    arr = np.atleast_1d(np.asarray(x, dtype=float))
    if arr.ndim != 1:
        raise ValueError("`x` must be a 1-D array.")
    n = len(arr)
    if n < 2:
        return np.ones(n, dtype=float)
    centered = arr - np.mean(arr)
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(centered, n=nfft)
    acf = np.fft.irfft(f * np.conjugate(f), n=nfft)[:n]
    acf /= n
    if normalize and acf[0] > 0:
        acf = acf / acf[0]
    return acf


def _auto_window(taus: np.ndarray, c: float) -> int:
    m = np.arange(len(taus)) < c * taus
    if np.any(m):
        return int(np.argmin(m))
    return len(taus) - 1


def integrated_autocorr_time(
    chains: np.ndarray,
    time_axis: int = 1,
    decorrelate: bool = False,
    c: float = 5.0,
) -> np.ndarray:
    """Estimate integrated autocorrelation time tau_int per parameter (Goodman–Weare).

    Uses Sokal's automated windowing on the ensemble-averaged autocorrelation
    function, matching ``emcee.autocorr.integrated_time`` without requiring
    ``emcee`` at import time.

    Parameters
    ----------
    chains : np.ndarray
        Shape ``(nwalkers, nsteps, ndim)`` when ``time_axis=1`` (default) or
        ``(nsteps, nwalkers, ndim)`` when ``time_axis=0``.
    time_axis : int, optional
        Axis indexing MCMC steps (0 or 1).
    decorrelate : bool, optional
        Rotate chains into covariance eigenvectors prior to computing ``tau_int``.
    c : float, optional
        Sokal window factor (default 5.0).
    """
    arr = np.asarray(chains, dtype=float)
    if arr.ndim != 3:
        raise ValueError("`chains` must be 3-D: (nwalkers, nsteps, ndim) or (nsteps, nwalkers, ndim).")
    if time_axis == 1:
        arr = np.swapaxes(arr, 0, 1)  # -> (nsteps, nwalkers, ndim)
    elif time_axis != 0:
        raise ValueError("`time_axis` must be 0 or 1.")

    if decorrelate:
        arr = decorrelate_chains(arr)

    nsteps, nwalkers, ndim = arr.shape
    taus = np.empty(ndim, dtype=float)
    for d in range(ndim):
        acf_mean = np.zeros(nsteps, dtype=float)
        for w in range(nwalkers):
            acf_mean += autocorr_function_1d(arr[:, w, d], normalize=True)
        acf_mean /= nwalkers
        cumulative = 2.0 * np.cumsum(acf_mean) - 1.0
        window = _auto_window(cumulative, c)
        taus[d] = max(1.0, float(cumulative[window]))
    return taus


def autocorr(
    chains: np.ndarray,
    time_axis: int = 1,
    decorrelate: bool = False,
    c: float = 5.0,
    quiet: bool = True,  # accepted for backward compatibility with emcee kwargs
) -> np.ndarray:
    """Backward-compatible alias for :func:`integrated_autocorr_time`."""
    _ = quiet
    return integrated_autocorr_time(chains, time_axis=time_axis, decorrelate=decorrelate, c=c)


def effective_sample_size(
    chains: np.ndarray,
    time_axis: int = 1,
    decorrelate: bool = False,
    c: float = 5.0,
) -> np.ndarray:
    """Estimate Effective Sample Size (ESS = total_samples / tau_int) per parameter."""
    arr = np.asarray(chains, dtype=float)
    if time_axis == 1:
        nwalkers, nsteps, _ = arr.shape
    else:
        nsteps, nwalkers, _ = arr.shape
    taus = integrated_autocorr_time(arr, time_axis=time_axis, decorrelate=decorrelate, c=c)
    return (nwalkers * nsteps) / taus
