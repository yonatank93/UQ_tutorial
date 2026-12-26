"""Plotting and publication-reporting helpers for UQ Tutorial notebooks."""

from .reporting import (
    format_parameter_table,
    plot_bootstrap_summary,
    plot_delta_bands,
    plot_fim_summary,
    plot_interval_forest,
    plot_laplace_comparison,
    plot_mcmc_diagnostics,
    plot_posterior_corner,
    plot_profile_likelihood,
    plot_residual_diagnostics,
    plot_tempering_summary,
)
from .style import (
    PALETTE,
    apply_tutorial_style,
    plot_calibration_diagram,
    plot_cost_surface,
    plot_prediction_band,
)

__all__ = [
    "PALETTE",
    "apply_tutorial_style",
    "plot_cost_surface",
    "plot_prediction_band",
    "plot_calibration_diagram",
    "format_parameter_table",
    "plot_residual_diagnostics",
    "plot_fim_summary",
    "plot_delta_bands",
    "plot_laplace_comparison",
    "plot_profile_likelihood",
    "plot_bootstrap_summary",
    "plot_mcmc_diagnostics",
    "plot_posterior_corner",
    "plot_tempering_summary",
    "plot_interval_forest",
]
