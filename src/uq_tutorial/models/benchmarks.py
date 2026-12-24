"""Synthetic 1-D regression benchmarks for stress-testing UQ methods.

Generates reproducible train/calibration/test splits across key regimes:
  - 'well_specified':    Rational decay + homoscedastic Gaussian noise
  - 'misspecified':      Perturbed true physics fit with a simpler rational model
  - 'heteroscedastic':   Noise variance grows across input space t
  - 'heavy_tailed':      Student-t (df=3) non-Gaussian noise
  - 'gap_extrapolation': Training gap in the middle + extrapolation tail
  - 'covariate_shift':   Shifted test distribution violating exchangeability
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .catalog import RationalModel

BenchmarkScenario = Literal[
    "well_specified",
    "misspecified",
    "heteroscedastic",
    "heavy_tailed",
    "gap_extrapolation",
    "covariate_shift",
]


@dataclass(frozen=True)
class RegressionDataset:
    """Container for a synthetic 1-D UQ regression experiment."""

    scenario: BenchmarkScenario
    t_train: np.ndarray
    y_train: np.ndarray
    sigma_train: np.ndarray
    t_grid: np.ndarray
    y_true_grid: np.ndarray
    sigma_true_grid: np.ndarray
    t_test: np.ndarray
    y_test: np.ndarray
    true_theta: np.ndarray
    description: str


def _true_signal(t: np.ndarray, theta: np.ndarray, misspecified: bool) -> np.ndarray:
    base = 1.0 / (theta[0] * t**2 + theta[1] * t + 1.0)
    if not misspecified:
        return base
    # Smooth oscillatory discrepancy not representable by the 2-parameter rational model
    return base + 0.115 * np.sin(2.4 * t) * np.exp(-0.18 * t)


def _true_noise_std(t: np.ndarray, base_sigma: float, heteroscedastic: bool) -> np.ndarray:
    if not heteroscedastic:
        return np.full_like(t, base_sigma, dtype=float)
    return base_sigma * (0.45 + 0.75 * (t / 3.0) ** 1.3)


def _sample_noise(
    rng: np.random.Generator,
    sigma: np.ndarray,
    heavy_tailed: bool,
) -> np.ndarray:
    if not heavy_tailed:
        return rng.normal(0.0, sigma)
    # Student-t with df=3 scaled to unit variance (Var(t_3) = 3)
    return sigma * (rng.standard_t(df=3.0, size=len(sigma)) / np.sqrt(3.0))


def make_regression_dataset(
    scenario: BenchmarkScenario = "well_specified",
    n_train: int = 32,
    n_test: int = 200,
    base_sigma: float = 0.05,
    seed: int = 1717,
) -> RegressionDataset:
    """Create a reproducible benchmark dataset for comparing UQ methods."""
    rng = np.random.default_rng(seed)
    true_theta = np.array([0.85, 1.10], dtype=float)

    misspecified = scenario == "misspecified"
    heteroscedastic = scenario == "heteroscedastic"
    heavy_tailed = scenario == "heavy_tailed"

    if scenario == "gap_extrapolation":
        n_left = n_train // 2
        n_right = n_train - n_left
        t_train = np.sort(
            np.concatenate([
                rng.uniform(0.05, 0.85, size=n_left),
                rng.uniform(1.85, 2.55, size=n_right),
            ])
        )
        t_test = rng.uniform(0.05, 3.6, size=n_test)
        t_grid = np.linspace(0.0, 3.8, 220)
        desc = "Data gap in t in [0.85, 1.85] plus extrapolation zone t > 2.55."
    elif scenario == "covariate_shift":
        t_train = np.sort(rng.uniform(0.05, 1.8, size=n_train))
        t_test = rng.uniform(1.6, 3.4, size=n_test)
        t_grid = np.linspace(0.0, 3.6, 220)
        desc = "Covariate shift: training on [0.05, 1.8], testing on [1.6, 3.4]."
    else:
        t_train = np.sort(rng.uniform(0.05, 3.0, size=n_train))
        t_test = rng.uniform(0.05, 3.0, size=n_test)
        t_grid = np.linspace(0.0, 3.2, 220)
        desc_map = {
            "well_specified": "Well-specified rational model with homoscedastic Gaussian noise.",
            "misspecified": "Model inadequacy: sinusoidal physics discrepancy absent from fitted model.",
            "heteroscedastic": "Input-dependent noise amplitude sigma(t) increasing with t.",
            "heavy_tailed": "Heavy-tailed Student-t (df=3) measurement noise.",
        }
        desc = desc_map[scenario]

    sigma_train_true = _true_noise_std(t_train, base_sigma, heteroscedastic)
    y_train = _true_signal(t_train, true_theta, misspecified) + _sample_noise(
        rng, sigma_train_true, heavy_tailed
    )

    sigma_test_true = _true_noise_std(t_test, base_sigma, heteroscedastic)
    y_test = _true_signal(t_test, true_theta, misspecified) + _sample_noise(
        rng, sigma_test_true, heavy_tailed
    )

    y_true_grid = _true_signal(t_grid, true_theta, misspecified)
    sigma_true_grid = _true_noise_std(t_grid, base_sigma, heteroscedastic)

    # Nominal reported error bar assumes constant base_sigma (realistic under misspecification)
    nominal_sigma = np.full_like(t_train, base_sigma, dtype=float)

    return RegressionDataset(
        scenario=scenario,
        t_train=t_train,
        y_train=y_train,
        sigma_train=nominal_sigma,
        t_grid=t_grid,
        y_true_grid=y_true_grid,
        sigma_true_grid=sigma_true_grid,
        t_test=t_test,
        y_test=y_test,
        true_theta=true_theta,
        description=desc,
    )


def build_rational_model_from_dataset(dataset: RegressionDataset) -> RationalModel:
    """Wrap a RegressionDataset's training split in a canonical RationalModel."""
    return RationalModel(
        N=2,
        t=dataset.t_train,
        data=dataset.y_train,
        data_error=dataset.sigma_train,
        bounds=((0.0, 4.0), (0.0, 4.0)),
    )
