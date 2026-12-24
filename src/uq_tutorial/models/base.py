"""Base classes and coordinate parameterizations for statistical models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

import numpy as np

ParameterizationMode = Literal["raw", "log"]


class ModelError(Exception):
    """Raised when a model is misconfigured or evaluated without required data."""

    def __init__(self, msg: str) -> None:
        super().__init__(msg)
        self.msg = msg


def default_transform(x: np.ndarray) -> np.ndarray:
    """Identity parameter transformation (raw coordinates)."""
    return np.asarray(x, dtype=float)


def log_to_raw_transform(phi: np.ndarray) -> np.ndarray:
    """Natural-log to raw parameter transformation: theta = exp(phi)."""
    return np.exp(np.asarray(phi, dtype=float))


@dataclass(frozen=True)
class ParameterSpec:
    """Metadata and domain bounds for a single model parameter."""

    name: str
    symbol: str
    latex: str
    bounds: tuple[float, float]
    safe_bounds: tuple[float, float]
    default_value: float


class BaseModel:
    """Base class for parameterized scientific models y = f(theta; t).

    Follows the canonical information-geometry conventions of Model Manifold Lab:
      - Whitened prediction: y_tilde_i(theta) = f(theta; t_i) / sigma_i
      - Standardized residual: r_i(theta) = (f(theta; t_i) - y_i) / sigma_i
      - Least-squares cost: C(theta) = 0.5 * sum_i r_i(theta)^2
      - Fisher Information Matrix: I(theta) = J_r(theta)^T J_r(theta)

    Parameters
    ----------
    N : int
        Number of model parameters.
    t : array-like of shape (M,)
        Independent observation coordinates.
    data : array-like of shape (M,), optional
        Observed data values.
    data_error : float or array-like of shape (M,), optional
        Standard deviations sigma_m > 0 for each observation (defaults to 1.0).
    parameterization : {'raw', 'log'}, optional
        Working coordinate scale. When 'log', working parameters phi = ln(theta)
        map to physical parameters via theta = exp(phi) with exact chain-rule
        Jacobians.
    transform : callable, optional
        Custom transform phi -> theta (overrides `parameterization` if supplied).
    bounds : sequence of (min, max) pairs, optional
        Box bounds in the working parameter coordinate space.
    """

    supports_log_parameterization: bool = False
    exchange_symmetric: bool = False

    def __init__(
        self,
        N: int,
        t: Sequence[float] | np.ndarray,
        data: Sequence[float] | np.ndarray | None = None,
        data_error: float | Sequence[float] | np.ndarray | None = None,
        parameterization: ParameterizationMode = "raw",
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        bounds: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        if N < 1:
            raise ModelError(f"Number of parameters N must be >= 1, got {N}.")
        self.N = int(N)
        self.t = np.asarray(t, dtype=float)
        if self.t.ndim != 1 or len(self.t) == 0:
            raise ModelError("Observation coordinates `t` must be a non-empty 1-D array.")
        self.M = int(len(self.t))

        if parameterization not in ("raw", "log"):
            raise ModelError(f"parameterization must be 'raw' or 'log', got {parameterization!r}.")
        if parameterization == "log" and transform is None and not self.supports_log_parameterization:
            raise ModelError(f"{self.__class__.__name__} does not support log parameterization.")
        self.parameterization: ParameterizationMode = parameterization
        self._custom_transform = transform is not None
        if transform is not None:
            self.transform = transform
        elif parameterization == "log":
            self.transform = log_to_raw_transform
        else:
            self.transform = default_transform

        self.data = None if data is None else _validate_vector(data, self.M, "data")
        if data_error is None:
            self.data_error = np.ones(self.M, dtype=float)
        elif np.ndim(data_error) == 0:
            val = float(data_error)
            if not np.isfinite(val) or val <= 0:
                raise ModelError(f"data_error must be positive and finite, got {val}.")
            self.data_error = np.full(self.M, val, dtype=float)
        else:
            err = _validate_vector(data_error, self.M, "data_error")
            if np.any(err <= 0):
                raise ModelError("All entries of data_error must be strictly positive.")
            self.data_error = err

        if bounds is None:
            self.bounds = self._default_bounds()
        else:
            if len(bounds) != self.N:
                raise ModelError(f"Expected {self.N} bound pairs, got {len(bounds)}.")
            self.bounds = tuple((float(lo), float(hi)) for lo, hi in bounds)

    def _default_bounds(self) -> tuple[tuple[float, float], ...]:
        if self.parameterization == "log":
            return tuple((-3.0, 3.0) for _ in range(self.N))
        return tuple((-5.0, 5.0) for _ in range(self.N))

    def _check_params(self, params: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(params, dtype=float)
        if arr.shape != (self.N,):
            raise ModelError(f"Expected parameter vector of shape ({self.N},), got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ModelError(f"Parameters must be finite, got {arr}.")
        return arr

    def _predict_raw(self, raw_params: np.ndarray, t: np.ndarray) -> np.ndarray:
        raise ModelError("Model prediction routine hasn't been implemented.")

    def _jacobian_raw(self, raw_params: np.ndarray, t: np.ndarray) -> np.ndarray | None:
        """Optional analytic Jacobian dy / d(raw_params) of shape (len(t), N)."""
        return None

    def predict(
        self,
        params: Sequence[float] | np.ndarray,
        t: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate model predictions y(t; params) at `t` (defaults to `self.t`)."""
        p = self._check_params(params)
        t_eval = self.t if t is None else np.asarray(t, dtype=float)
        raw = np.asarray(self.transform(p), dtype=float)
        return np.asarray(self._predict_raw(raw, t_eval), dtype=float)

    def whiten(self, values: Sequence[float] | np.ndarray) -> np.ndarray:
        """Scale a prediction or data vector into whitened coordinates y / sigma."""
        arr = _validate_vector(values, self.M, "values")
        return arr / self.data_error

    def residual(self, params: Sequence[float] | np.ndarray) -> np.ndarray:
        """Evaluate standardized residuals r_m(theta) = (f(theta; t_m) - y_m) / sigma_m."""
        check_data(self.data, self.data_error, self.M)
        preds = self.predict(params)
        return (preds - self.data) / self.data_error

    def cost(self, params: Sequence[float] | np.ndarray) -> float:
        """Evaluate least-squares cost C(theta) = 0.5 * ||r(theta)||_2^2."""
        res = self.residual(params)
        return float(0.5 * np.dot(res, res))

    def log_likelihood(self, params: Sequence[float] | np.ndarray) -> float:
        """Gaussian log-likelihood up to an additive constant: -C(theta)."""
        return -self.cost(params)

    def finite_difference_jacobian(
        self,
        params: Sequence[float] | np.ndarray,
        t: Sequence[float] | np.ndarray | None = None,
        step: float = 1e-6,
    ) -> np.ndarray:
        """Central finite-difference unweighted Jacobian dy / d(params)."""
        p = self._check_params(params)
        t_eval = self.t if t is None else np.asarray(t, dtype=float)
        m = len(t_eval)
        J = np.zeros((m, self.N), dtype=float)
        for j in range(self.N):
            h = max(step, step * abs(p[j]))
            p_plus = p.copy()
            p_minus = p.copy()
            p_plus[j] += h
            p_minus[j] -= h
            J[:, j] = (self.predict(p_plus, t_eval) - self.predict(p_minus, t_eval)) / (2.0 * h)
        return J

    def jacobian(
        self,
        params: Sequence[float] | np.ndarray,
        t: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Unweighted Jacobian J[m, n] = d f(params; t_m) / d params_n."""
        p = self._check_params(params)
        t_eval = self.t if t is None else np.asarray(t, dtype=float)
        if not self._custom_transform:
            raw = np.asarray(self.transform(p), dtype=float)
            J_raw = self._jacobian_raw(raw, t_eval)
            if J_raw is not None:
                if self.parameterization == "log":
                    return J_raw * raw[np.newaxis, :]
                return J_raw
        return self.finite_difference_jacobian(p, t_eval)

    def whitened_jacobian(self, params: Sequence[float] | np.ndarray) -> np.ndarray:
        """Residual Jacobian J_r[m, n] = (1 / sigma_m) * d f(params; t_m) / d params_n."""
        J = self.jacobian(params)
        return J / self.data_error[:, np.newaxis]

    def cost_gradient(self, params: Sequence[float] | np.ndarray) -> np.ndarray:
        """Exact gradient of least-squares cost: grad C(theta) = J_r(theta)^T r(theta)."""
        Jr = self.whitened_jacobian(params)
        r = self.residual(params)
        return Jr.T @ r

    def fisher_information(self, params: Sequence[float] | np.ndarray) -> np.ndarray:
        """Fisher Information Matrix I(theta) = J_r(theta)^T J_r(theta)."""
        Jr = self.whitened_jacobian(params)
        return Jr.T @ Jr

    def with_data(
        self,
        data: Sequence[float] | np.ndarray,
        data_error: float | Sequence[float] | np.ndarray | None = None,
        t: Sequence[float] | np.ndarray | None = None,
    ) -> BaseModel:
        """Return a shallow-copied model bound to new observations without mutating self."""
        clone = deepcopy(self)
        if t is not None:
            clone.t = np.asarray(t, dtype=float)
            clone.M = int(len(clone.t))
            if hasattr(clone, "_rebuild_design_matrix"):
                clone._rebuild_design_matrix()
        clone.data = _validate_vector(data, clone.M, "data")
        if data_error is not None:
            if np.ndim(data_error) == 0:
                val = float(data_error)
                if not np.isfinite(val) or val <= 0:
                    raise ModelError(f"data_error must be positive and finite, got {val}.")
                clone.data_error = np.full(clone.M, val, dtype=float)
            else:
                err = _validate_vector(data_error, clone.M, "data_error")
                if np.any(err <= 0):
                    raise ModelError("All entries of data_error must be strictly positive.")
                clone.data_error = err
        elif len(clone.data_error) != clone.M:
            clone.data_error = np.ones(clone.M, dtype=float)
        return clone

    def reparameterize(
        self,
        mode: ParameterizationMode,
        bounds: Sequence[tuple[float, float]] | None = None,
    ) -> BaseModel:
        """Return a new model instance in 'raw' or 'log' parameter coordinates."""
        if mode == self.parameterization and bounds is None and not self._custom_transform:
            return deepcopy(self)
        if mode == "log" and not self.supports_log_parameterization:
            raise ModelError(f"{self.__class__.__name__} does not support log parameterization.")
        clone = deepcopy(self)
        clone.parameterization = mode
        clone._custom_transform = False
        clone.transform = log_to_raw_transform if mode == "log" else default_transform
        clone.bounds = (
            tuple((float(lo), float(hi)) for lo, hi in bounds)
            if bounds is not None
            else clone._default_bounds()
        )
        return clone


def _validate_vector(values: Sequence[float] | np.ndarray, length: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or len(arr) != length:
        raise ModelError(f"Expected 1-D `{name}` of length {length}, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ModelError(f"`{name}` must contain finite values.")
    return arr


def check_data(
    data: np.ndarray | None,
    error: np.ndarray | None,
    expected_length: int | None = None,
) -> None:
    """Validate that observed data and positive error bars are configured."""
    if data is None:
        raise ModelError("Please set the observed data and error bars on the model.")
    if error is None:
        raise ModelError("Please set positive error bars on the model.")
    if expected_length is not None and (len(data) != expected_length or len(error) != expected_length):
        raise ModelError(
            f"Data (len {len(data)}) and error (len {len(error)}) must match M={expected_length}."
        )
    if np.any(np.asarray(error) <= 0):
        raise ModelError("All error bar values must be strictly positive.")
