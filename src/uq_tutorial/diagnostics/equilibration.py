"""Burn-in / equilibration time estimation via Marginal Standard Error Rule (MSER)."""

from __future__ import annotations

import numpy as np


def _standard_error_squared(series: np.ndarray) -> float:
    n = len(series)
    if n <= 1:
        return float("inf")
    return float(np.var(series, ddof=1) / n)


def mser(
    chain: np.ndarray,
    dmin: int = 0,
    dstep: int = 10,
    dmax: int | None = None,
    batch_size: int = 1,
    full_output: bool = False,
) -> int | dict[str, object]:
    """Estimate equilibration (burn-in) index using MSER / MSER-m (White, 1997).

    Discards the first ``d`` samples (or batches of size ``batch_size``) and
    minimizes the squared standard error of the remaining tail:
        ``MSE(d) = Var(psi[d:]) / (L - d)``.

    To prevent spurious tail minima when very few samples remain, ``dmax``
    defaults to half the chain length (``len(chain) // 2``).

    Parameters
    ----------
    chain : 1-D np.ndarray
        Time series for a single walker and parameter.
    dmin : int, optional
        Minimum discard index in raw chain steps (default 0).
    dstep : int, optional
        Step increment in batches when scanning candidate cutoffs (default 10).
    dmax : int, optional
        Maximum discard index in raw chain steps (defaults to ``len(chain) // 2``).
    batch_size : int, optional
        Batch width ``m`` for MSER-m averaging (use ``batch_size=5`` for MSER-5).
    full_output : bool, optional
        If True, returns a dictionary with ``dstar``, ``candidates``, and ``SE2``.
    """
    arr = np.asarray(chain, dtype=float)
    if arr.ndim != 1 or len(arr) < 4:
        raise ValueError("`chain` must be a 1-D array with at least 4 samples.")
    if batch_size < 1:
        raise ValueError("`batch_size` must be >= 1.")

    raw_len = len(arr)
    if batch_size > 1:
        n_batches = raw_len // batch_size
        series = arr[: n_batches * batch_size].reshape(n_batches, batch_size).mean(axis=1)
    else:
        series = arr

    n = len(series)
    b_min = max(0, dmin // batch_size)
    b_max = (n // 2) if dmax is None else min(n - 2, max(b_min + 1, dmax // batch_size))
    b_step = max(1, dstep // batch_size)

    candidates = list(range(b_min, max(b_min + 1, b_max), b_step))
    se2_list = [_standard_error_squared(series[d:]) for d in candidates]

    best_idx = int(np.argmin(se2_list))
    dstar = int(min(candidates[best_idx] * batch_size, raw_len - 1))

    if full_output:
        return {
            "dstar": dstar,
            "candidates": np.array(candidates, dtype=int) * batch_size,
            "SE2": np.asarray(se2_list, dtype=float),
        }
    return dstar
