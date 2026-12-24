"""Canonical models and synthetic UQ benchmark datasets."""

from .base import BaseModel, ModelError, ParameterizationMode, ParameterSpec, check_data
from .benchmarks import (
    BenchmarkScenario,
    RegressionDataset,
    build_rational_model_from_dataset,
    make_regression_dataset,
)
from .catalog import (
    LINEAR_DEFAULTS,
    RATIONAL_DEFAULTS,
    TWO_EXPONENTIAL_DEFAULTS,
    ExponentialModel,
    FractionalModel,
    LinearModel,
    RationalModel,
    make_linear_model,
    make_rational_model,
    make_two_exponential_model,
)

__all__ = [
    "BaseModel",
    "ModelError",
    "ParameterizationMode",
    "ParameterSpec",
    "check_data",
    "LinearModel",
    "RationalModel",
    "FractionalModel",
    "ExponentialModel",
    "LINEAR_DEFAULTS",
    "RATIONAL_DEFAULTS",
    "TWO_EXPONENTIAL_DEFAULTS",
    "make_linear_model",
    "make_rational_model",
    "make_two_exponential_model",
    "BenchmarkScenario",
    "RegressionDataset",
    "make_regression_dataset",
    "build_rational_model_from_dataset",
]
