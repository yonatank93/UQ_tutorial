"""Canonical parametric models aligned with Model Manifold Lab.

All three models share exact analytical Jacobians, default observation designs,
observed datasets, and domain bounds with Model Manifold Lab:
  1. LinearModel:         y(t; theta) = theta_1 * t + theta_2   (general degree N-1)
  2. RationalModel:       y(t; theta) = 1 / (theta_1 * t^2 + theta_2 * t + 1)
  3. ExponentialModel:    y(t; theta) = sum_{n=1}^N exp(-theta_n * t)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .base import BaseModel, ParameterizationMode

# Canonical Model Manifold Lab defaults for N = 2, M = 3
LINEAR_DEFAULTS = {
    "t": np.array([-1.0, 0.0, 1.0], dtype=float),
    "data": np.array([-0.85, 0.55, 1.35], dtype=float),
    "sigma": np.array([1.0, 1.0, 1.0], dtype=float),
    "bounds_raw": ((-2.0, 2.0), (-2.0, 2.0)),
    "input_domain": (-1.5, 1.5),
    "initial_theta": np.array([-0.9, 1.4], dtype=float),
}

RATIONAL_DEFAULTS = {
    "t": np.array([0.35, 1.0, 2.5], dtype=float),
    "data": np.array([0.71, 0.27, 0.19], dtype=float),
    "sigma": np.array([1.0, 1.0, 1.0], dtype=float),
    "bounds_raw": ((0.0, 4.0), (0.0, 4.0)),
    "bounds_log": ((-3.0, 3.0), (-3.0, 3.0)),
    "input_domain": (0.0, 3.0),
    "initial_theta": np.array([2.6, 2.8], dtype=float),
}

TWO_EXPONENTIAL_DEFAULTS = {
    "t": np.array([0.25, 1.0, 3.5], dtype=float),
    "data": np.array([1.65, 0.65, 0.42], dtype=float),
    "sigma": np.array([1.0, 1.0, 1.0], dtype=float),
    "bounds_raw": ((0.0, 4.0), (0.0, 4.0)),
    "bounds_log": ((-3.0, 3.0), (-3.0, 3.0)),
    "input_domain": (0.0, 4.5),
    "initial_theta": np.array([1.1, 2.8], dtype=float),
}


class LinearModel(BaseModel):
    """Polynomial linear model in descending powers matching Model Manifold Lab.

    For ``N = 2``:
        ``f(theta; t) = theta_1 * t + theta_2``  (slope ``theta[0]``, intercept ``theta[1]``).
    For general ``N``:
        ``f(theta; t) = sum_{k=0}^{N-1} theta_k * t^{N - 1 - k}``.
    """

    supports_log_parameterization: bool = False
    exchange_symmetric: bool = False

    def __init__(
        self,
        N: int = 2,
        t: Sequence[float] | np.ndarray = LINEAR_DEFAULTS["t"],
        data: Sequence[float] | np.ndarray | None = None,
        data_error: float | Sequence[float] | np.ndarray | None = None,
        parameterization: ParameterizationMode = "raw",
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        bounds: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        super().__init__(
            N=N,
            t=t,
            data=data,
            data_error=data_error,
            parameterization=parameterization,
            transform=transform,
            bounds=bounds,
        )
        self._rebuild_design_matrix()

    def _default_bounds(self) -> tuple[tuple[float, float], ...]:
        return tuple((-2.0, 2.0) for _ in range(self.N))

    def _rebuild_design_matrix(self) -> None:
        self.J = np.column_stack([self.t ** (self.N - 1 - k) for k in range(self.N)])

    def _predict_raw(self, raw_params: np.ndarray, t: np.ndarray) -> np.ndarray:
        design = np.column_stack([t ** (self.N - 1 - k) for k in range(self.N)])
        return design @ raw_params

    def _jacobian_raw(self, raw_params: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.column_stack([t ** (self.N - 1 - k) for k in range(self.N)])


class RationalModel(BaseModel):
    """Pole-free nonlinear rational decay model matching Model Manifold Lab.

    For ``N = 2``:
        ``f(theta; t) = 1 / (theta_1 * t^2 + theta_2 * t + 1)``.
    For general ``N``:
        ``f(theta; t) = 1 / (1 + sum_{k=0}^{N-1} theta_k * t^{N - k})``.

    Strictly pole-free for ``theta_k >= 0`` and ``t >= 0`` (denominator >= 1),
    producing a smooth curved, non-symmetric model manifold with no fold.
    """

    supports_log_parameterization: bool = True
    exchange_symmetric: bool = False

    def __init__(
        self,
        N: int = 2,
        t: Sequence[float] | np.ndarray = RATIONAL_DEFAULTS["t"],
        data: Sequence[float] | np.ndarray | None = None,
        data_error: float | Sequence[float] | np.ndarray | None = None,
        parameterization: ParameterizationMode = "raw",
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        bounds: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        super().__init__(
            N=N,
            t=t,
            data=data,
            data_error=data_error,
            parameterization=parameterization,
            transform=transform,
            bounds=bounds,
        )

    def _default_bounds(self) -> tuple[tuple[float, float], ...]:
        if self.parameterization == "log":
            return tuple((-3.0, 3.0) for _ in range(self.N))
        return tuple((0.0, 4.0) for _ in range(self.N))

    def _predict_raw(self, raw_params: np.ndarray, t: np.ndarray) -> np.ndarray:
        powers = np.column_stack([t ** (self.N - k) for k in range(self.N)])
        denom = 1.0 + powers @ raw_params
        return 1.0 / denom

    def _jacobian_raw(self, raw_params: np.ndarray, t: np.ndarray) -> np.ndarray:
        powers = np.column_stack([t ** (self.N - k) for k in range(self.N)])
        denom = 1.0 + powers @ raw_params
        return -powers / (denom[:, np.newaxis] ** 2)


class FractionalModel(RationalModel):
    """Backward-compatible alias for :class:`RationalModel`."""


class ExponentialModel(BaseModel):
    """Sum-of-decaying-exponentials model matching Model Manifold Lab.

    ``f(theta; t) = sum_{n=0}^{N-1} exp(-theta_n * t)``.

    For ``N = 2``, ``f(theta; t) = exp(-theta_1 * t) + exp(-theta_2 * t)``, the
    classic sloppy-model archetype of Transtrum, Machta, and Sethna (2010, 2011)
    featuring exchange symmetry across the fold ``theta_1 = theta_2``.
    """

    supports_log_parameterization: bool = True
    exchange_symmetric: bool = True

    def __init__(
        self,
        N: int = 2,
        t: Sequence[float] | np.ndarray = TWO_EXPONENTIAL_DEFAULTS["t"],
        data: Sequence[float] | np.ndarray | None = None,
        data_error: float | Sequence[float] | np.ndarray | None = None,
        parameterization: ParameterizationMode = "raw",
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        bounds: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        super().__init__(
            N=N,
            t=t,
            data=data,
            data_error=data_error,
            parameterization=parameterization,
            transform=transform,
            bounds=bounds,
        )

    def _default_bounds(self) -> tuple[tuple[float, float], ...]:
        if self.parameterization == "log":
            return tuple((-3.0, 3.0) for _ in range(self.N))
        return tuple((0.0, 4.0) for _ in range(self.N))

    def _predict_raw(self, raw_params: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.sum(np.exp(-np.outer(t, raw_params)), axis=1)

    def _jacobian_raw(self, raw_params: np.ndarray, t: np.ndarray) -> np.ndarray:
        return -t[:, np.newaxis] * np.exp(-np.outer(t, raw_params))


def make_linear_model(
    t: Sequence[float] | np.ndarray | None = None,
    data: Sequence[float] | np.ndarray | None = None,
    data_error: float | Sequence[float] | np.ndarray | None = None,
) -> LinearModel:
    """Construct the canonical 2-parameter LinearModel with Model Manifold Lab defaults."""
    return LinearModel(
        N=2,
        t=LINEAR_DEFAULTS["t"] if t is None else t,
        data=LINEAR_DEFAULTS["data"] if data is None else data,
        data_error=LINEAR_DEFAULTS["sigma"] if data_error is None else data_error,
        bounds=LINEAR_DEFAULTS["bounds_raw"],
    )


def make_rational_model(
    t: Sequence[float] | np.ndarray | None = None,
    data: Sequence[float] | np.ndarray | None = None,
    data_error: float | Sequence[float] | np.ndarray | None = None,
    parameterization: ParameterizationMode = "raw",
) -> RationalModel:
    """Construct the canonical 2-parameter RationalModel with Model Manifold Lab defaults."""
    bounds = (
        RATIONAL_DEFAULTS["bounds_log"]
        if parameterization == "log"
        else RATIONAL_DEFAULTS["bounds_raw"]
    )
    return RationalModel(
        N=2,
        t=RATIONAL_DEFAULTS["t"] if t is None else t,
        data=RATIONAL_DEFAULTS["data"] if data is None else data,
        data_error=RATIONAL_DEFAULTS["sigma"] if data_error is None else data_error,
        parameterization=parameterization,
        bounds=bounds,
    )


def make_two_exponential_model(
    t: Sequence[float] | np.ndarray | None = None,
    data: Sequence[float] | np.ndarray | None = None,
    data_error: float | Sequence[float] | np.ndarray | None = None,
    parameterization: ParameterizationMode = "raw",
) -> ExponentialModel:
    """Construct the canonical 2-parameter Sum-of-Two-Exponentials model."""
    bounds = (
        TWO_EXPONENTIAL_DEFAULTS["bounds_log"]
        if parameterization == "log"
        else TWO_EXPONENTIAL_DEFAULTS["bounds_raw"]
    )
    return ExponentialModel(
        N=2,
        t=TWO_EXPONENTIAL_DEFAULTS["t"] if t is None else t,
        data=TWO_EXPONENTIAL_DEFAULTS["data"] if data is None else data,
        data_error=TWO_EXPONENTIAL_DEFAULTS["sigma"] if data_error is None else data_error,
        parameterization=parameterization,
        bounds=bounds,
    )
