"""Uncertainty Quantification (UQ) Tutorial Python package.

Provides canonical nonlinear models aligned with Model Manifold Lab, nonlinear
least-squares fitting, classical & modern UQ methods (FIM, Delta Method,
Laplace Approximation, Profile Likelihood, Bootstrapping, MCMC / HMC / Parallel
Tempering & Model Inadequacy, Gaussian Processes, Feature-Space Distance UQ,
and Conformal Prediction), plus MCMC and UQ calibration diagnostics.
"""

from . import core, diagnostics, methods, models, plotting
from .models import (
    BaseModel,
    ExponentialModel,
    FractionalModel,
    LinearModel,
    ModelError,
    RationalModel,
    make_linear_model,
    make_rational_model,
    make_regression_dataset,
    make_two_exponential_model,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "core",
    "diagnostics",
    "methods",
    "models",
    "plotting",
    "BaseModel",
    "LinearModel",
    "RationalModel",
    "FractionalModel",
    "ExponentialModel",
    "ModelError",
    "make_linear_model",
    "make_rational_model",
    "make_two_exponential_model",
    "make_regression_dataset",
]
