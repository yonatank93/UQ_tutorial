"""Unit tests for publication plotting and result-presentation helpers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from uq_tutorial.core import evaluate_cost_grid, fit_model
from uq_tutorial.methods import (
    compute_fim,
    delta_method_predictions,
    fim_ellipse_points,
    laplace_approximation,
    parametric_bootstrap,
    profile_likelihood_parameter,
)
from uq_tutorial.models import make_rational_model
from uq_tutorial.plotting import (
    apply_tutorial_style,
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


def test_format_parameter_table_styles() -> None:
    md = format_parameter_table(
        names=["theta_1", "theta_2"],
        estimates=[0.88, 1.07],
        ci_lower=[0.52, None],
        ci_upper=[1.34, 1.85],
        std=[0.21, 0.38],
        notes=["identifiable", "practically unidentifiable"],
        style="markdown",
    )
    assert "| Parameter" in md
    assert "theta_1" in md
    assert "-inf" in md

    tex = format_parameter_table(
        names=[r"$\theta_1$"],
        estimates=[0.88],
        ci_lower=[0.52],
        ci_upper=[1.34],
        style="latex",
    )
    assert r"\begin{tabular}" in tex
    assert "^{+" in tex

    plain = format_parameter_table(
        names=["theta_1"],
        estimates=[0.88],
        ci_lower=[0.52],
        ci_upper=[1.34],
        style="plain",
    )
    assert "theta_1" in plain


def test_reporting_plot_helpers_render_cleanly() -> None:
    apply_tutorial_style()
    model = make_rational_model(data_error=0.08)
    fit = fit_model(model)
    fim = compute_fim(model, fit.theta)
    t_eval = np.linspace(0.0, 3.0, 40)
    delta = delta_method_predictions(model, fit.theta, fim.covariance, t_eval)
    lap = laplace_approximation(model, prior_mean=[1.4, 1.4], prior_cov=0.8**2 * np.eye(2))
    prof = profile_likelihood_parameter(model, param_index=0, n_grid=25, fit=fit)
    boot = parametric_bootstrap(model, n_boot=25, t_eval=t_eval, seed=11)

    P0, P1, LOSS = evaluate_cost_grid(model, bounds=((0.0, 2.5), (0.0, 2.5)), resolution=25)
    ell68 = fim_ellipse_points(fit.theta, fim.fim, delta_c=0.5, n_points=50)
    ell95 = fim_ellipse_points(fit.theta, fim.fim, delta_c=1.92, n_points=50)
    lap_ell = fim_ellipse_points(lap.theta_map, lap.posterior_precision, delta_c=1.92, n_points=50)

    fig, _ = plot_residual_diagnostics(
        model.t, model.data, model.predict(fit.theta), model.data_error, t_eval, delta.mean
    )
    plt.close(fig)

    fig, _ = plot_fim_summary(
        P0, P1, LOSS, fit.theta, fim.fim, ell68, ell95,
        fim.eigenvalues, fim.eigenvectors, fim.conditional_std, fim.marginal_std,
    )
    plt.close(fig)

    fig, _ = plot_delta_bands(
        t_eval, delta.mean, delta.conf_lower, delta.conf_upper, delta.pred_lower, delta.pred_upper,
        t_data=model.t, y_data=model.data, sigma_data=model.data_error,
        stiff_std=0.4 * delta.epistemic_std, sloppy_std=0.9 * delta.epistemic_std,
    )
    plt.close(fig)

    fig, _ = plot_laplace_comparison(
        P0, P1, LOSS, fit.theta, lap.theta_map, [1.4, 1.4], 0.8,
        ell95, lap_ell, lap.marginal_std, fim.marginal_std,
    )
    plt.close(fig)

    ax = plot_profile_likelihood(
        prof.grid, prof.delta_cost, prof.quadratic_delta_cost,
        estimate=float(fit.theta[0]), ci_lower=prof.ci_lower, ci_upper=prof.ci_upper,
        status=prof.identifiability, title="Profile test",
    )
    plt.close(ax.figure)

    assert boot.pred_samples is not None
    fig, _ = plot_bootstrap_summary(
        boot.theta_samples, fit.theta, t_eval, boot.pred_samples,
        model.t, model.data, model.data_error, fim_ell=ell95,
    )
    plt.close(fig)

    rng = np.random.default_rng(7)
    chains = rng.normal(loc=fit.theta, scale=0.1, size=(4, 80, 2))
    fig, _ = plot_mcmc_diagnostics(
        chains, burnin=10, acf_curve=np.exp(-np.arange(20) / 4.0),
        tau_int=4.0, ess=(120.0, 110.0), rhat_multi=1.01, acceptance_rate=0.35,
    )
    plt.close(fig)

    fig, _ = plot_posterior_corner(chains.reshape(-1, 2), truths=fit.theta)
    plt.close(fig)

    preds_cold = delta.mean[None, :] + rng.normal(0.0, 0.02, size=(25, len(t_eval)))
    preds_temp = delta.mean[None, :] + rng.normal(0.0, 0.08, size=(25, len(t_eval)))
    fig, _ = plot_tempering_summary(
        t_eval, preds_cold, preds_temp, model.t, model.data, model.data_error, delta.mean, temp_star=8.5
    )
    plt.close(fig)

    ax = plot_interval_forest(
        ["FIM", "Profile", "Bootstrap"],
        [0.88, 0.88, 0.89],
        [0.52, 0.48, 0.50],
        [1.24, 1.38, 1.33],
        truth=0.88,
    )
    plt.close(ax.figure)
