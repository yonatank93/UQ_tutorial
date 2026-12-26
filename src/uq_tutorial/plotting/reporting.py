"""Publication-ready UQ result presentation and reporting helpers.

Provides standardized tables and multi-panel figures used across scientific
papers and engineering reports for every method covered in Modules 1 and 2:

- ``format_parameter_table`` — plain-text / Markdown / LaTeX parameter summary table
- ``plot_residual_diagnostics`` — fit, standardized residuals, and Normal Q-Q check
- ``plot_fim_summary`` — confidence ellipses, stiff/sloppy axes, conditional vs. marginal widths
- ``plot_delta_bands`` — nested epistemic confidence & total prediction bands + variance share
- ``plot_laplace_comparison`` — prior, likelihood, and Laplace MAP ellipses + 1-D marginals
- ``plot_profile_likelihood`` — 1-D Wilks profile curve vs. quadratic FIM/Delta reference
- ``plot_bootstrap_summary`` — parameter refit cloud/marginals + spaghetti prediction bands
- ``plot_mcmc_diagnostics`` — multi-walker traces, MSER burn-in, ACF, ESS, and R-hat summary
- ``plot_posterior_corner`` — publication corner/pair plot with median + 68%/95% credible intervals
- ``plot_tempering_summary`` — Parallel Tempering mode balance or T=1 vs. T* inadequacy bands
- ``plot_interval_forest`` — side-by-side forest/whisker interval comparison across methods
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, probplot

from .style import PALETTE, plot_cost_surface, plot_prediction_band


def _fmt_num(val: float | None, precision: int = 3) -> str:
    if val is None or not np.isfinite(val):
        return "unbounded"
    return f"{float(val):.{precision}f}"


def format_parameter_table(
    names: Sequence[str],
    estimates: Sequence[float],
    ci_lower: Sequence[float | None],
    ci_upper: Sequence[float | None],
    std: Sequence[float] | None = None,
    notes: Sequence[str] | None = None,
    confidence: float = 0.95,
    precision: int = 3,
    style: str = "markdown",
) -> str:
    """Format parameter estimates and confidence/credible intervals for papers or notebooks.

    Parameters
    ----------
    names : sequence of str
        Parameter labels (e.g. ``["theta_1", "theta_2"]`` or LaTeX strings).
    estimates : sequence of float
        Point estimates (MLE, MAP, or posterior median/mean).
    ci_lower, ci_upper : sequence of float or None
        Lower and upper interval bounds (``None`` denotes an unbounded side).
    std : sequence of float, optional
        Standard errors or posterior standard deviations.
    notes : sequence of str, optional
        Optional status column (e.g., identifiability class or ESS).
    confidence : float, default=0.95
        Nominal interval level displayed in the column header.
    precision : int, default=3
        Number of decimal places.
    style : {"markdown", "latex", "plain"}, default="markdown"
        Output table formatting style.

    Returns
    -------
    str
        Formatted summary table ready to print, embed in Markdown, or paste into LaTeX.
    """
    pct = int(round(confidence * 100))
    headers = ["Parameter", "Estimate"]
    if std is not None:
        headers.append("Std")
    headers.append(f"{pct}% Interval")
    headers.append("Asymmetric Form")
    if notes is not None:
        headers.append("Status / Note")

    rows: list[list[str]] = []
    for i, name in enumerate(names):
        est = float(estimates[i])
        lo = ci_lower[i]
        hi = ci_upper[i]
        lo_str = "-inf" if (lo is None or not np.isfinite(lo)) else f"{float(lo):.{precision}f}"
        hi_str = "+inf" if (hi is None or not np.isfinite(hi)) else f"{float(hi):.{precision}f}"
        interval_str = f"[{lo_str}, {hi_str}]"

        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            plus = float(hi) - est
            minus = est - float(lo)
            if style == "latex":
                asym = f"${est:.{precision}f}^{{+{plus:.{precision}f}}}_{{-{minus:.{precision}f}}}$"
            else:
                asym = f"{est:.{precision}f} (+{plus:.{precision}f} / -{minus:.{precision}f})"
        else:
            asym = f"{est:.{precision}f} (open)"

        row = [str(name), f"{est:.{precision}f}"]
        if std is not None:
            row.append(_fmt_num(float(std[i]), precision))
        row.extend([interval_str, asym])
        if notes is not None:
            row.append(str(notes[i]))
        rows.append(row)

    if style == "latex":
        col_spec = "l" + "r" * (len(headers) - 1)
        lines = [
            f"\\begin{{tabular}}{{{col_spec}}}",
            "\\hline",
            " & ".join(headers) + r" \\",
            "\\hline",
        ]
        for r in rows:
            lines.append(" & ".join(r) + r" \\")
        lines.extend(["\\hline", "\\end{tabular}"])
        return "\n".join(lines)

    widths = [max(len(headers[c]), *(len(r[c]) for r in rows)) for c in range(len(headers))]
    if style == "plain":
        sep = "  "
        lines = [
            sep.join(headers[c].ljust(widths[c]) for c in range(len(headers))),
            sep.join("-" * widths[c] for c in range(len(headers))),
        ]
        for r in rows:
            lines.append(sep.join(r[c].ljust(widths[c]) for c in range(len(headers))))
        return "\n".join(lines)

    # Default: Markdown table
    lines = [
        "| " + " | ".join(headers[c].ljust(widths[c]) for c in range(len(headers))) + " |",
        "| " + " | ".join("-" * widths[c] for c in range(len(headers))) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r[c].ljust(widths[c]) for c in range(len(headers))) + " |")
    return "\n".join(lines)


def plot_residual_diagnostics(
    t_train: np.ndarray,
    y_train: np.ndarray,
    y_hat_train: np.ndarray,
    sigma_train: np.ndarray,
    t_grid: np.ndarray | None = None,
    y_hat_grid: np.ndarray | None = None,
    y_true_grid: np.ndarray | None = None,
    band_lower: np.ndarray | None = None,
    band_upper: np.ndarray | None = None,
    title: str = "Regression Fit & Residual Diagnostics",
) -> tuple[plt.Figure, np.ndarray]:
    """Standard 3-panel regression & residual check (Fit, Standardized Residuals, Normal Q-Q)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1))

    # Panel 1: Fit & data
    if t_grid is not None and y_hat_grid is not None:
        if band_lower is not None and band_upper is not None:
            axes[0].fill_between(
                t_grid, band_lower, band_upper, color=PALETTE["model"], alpha=0.22, label="95% band"
            )
        axes[0].plot(t_grid, y_hat_grid, color=PALETTE["model"], lw=2.0, label="Model fit")
    if t_grid is not None and y_true_grid is not None:
        axes[0].plot(t_grid, y_true_grid, "--", color="#172b4d", lw=1.4, label="True curve")
    axes[0].errorbar(
        t_train,
        y_train,
        yerr=sigma_train,
        fmt="o",
        ms=4.5,
        capsize=2.5,
        color=PALETTE["data"],
        alpha=0.85,
        label=r"Data ($\pm\sigma$)",
    )
    axes[0].set_xlabel(r"$t$")
    axes[0].set_ylabel(r"$y(t)$")
    axes[0].set_title("1. Data & Model Fit")
    axes[0].legend(fontsize=8.2)

    # Panel 2: Standardized residuals vs t
    z = (y_train - y_hat_train) / np.maximum(sigma_train, 1e-12)
    axes[1].axhline(0.0, color="#172b4d", lw=1.0)
    axes[1].axhspan(-2.0, 2.0, color=PALETTE["model"], alpha=0.09, label=r"$\pm 2\sigma$ band")
    axes[1].axhline(2.0, color=PALETTE["muted"], lw=0.9, ls="--")
    axes[1].axhline(-2.0, color=PALETTE["muted"], lw=0.9, ls="--")
    axes[1].stem(t_train, z, linefmt="#94a3b8", markerfmt="o", basefmt=" ")
    axes[1].scatter(t_train, z, color=PALETTE["residual"], s=28, zorder=5)
    chi2_red = float(np.sum(z**2) / max(len(z) - 2, 1))
    axes[1].set_xlabel(r"$t$")
    axes[1].set_ylabel(r"Standardized residual $z_m = (y_m - \hat{y}_m)/\sigma_m$")
    axes[1].set_title(rf"2. Residuals ($\chi^2/\mathrm{{dof}} = {chi2_red:.2f}$)")
    axes[1].legend(fontsize=8.2, loc="best")

    # Panel 3: Normal Q-Q plot
    (osm, osr), (slope, intercept, _) = probplot(z, dist="norm")
    axes[2].scatter(osm, osr, color=PALETTE["accent"], s=28, alpha=0.85, label="Empirical quantiles")
    ref_x = np.linspace(min(float(np.min(osm)), -2.5), max(float(np.max(osm)), 2.5), 50)
    axes[2].plot(ref_x, ref_x, "k--", lw=1.2, label=r"Ideal $\mathcal{N}(0,1)$")
    axes[2].plot(ref_x, slope * ref_x + intercept, color=PALETTE["fim"], lw=1.2, alpha=0.7, label="Linear fit")
    axes[2].set_xlabel("Theoretical Normal Quantile")
    axes[2].set_ylabel("Observed Residual Quantile")
    axes[2].set_title(rf"3. Normal Q–Q ($\max |z| = {np.max(np.abs(z)):.2f}$)")
    axes[2].legend(fontsize=8.2, loc="upper left")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_fim_summary(
    P0: np.ndarray,
    P1: np.ndarray,
    LOSS: np.ndarray,
    theta_hat: Sequence[float],
    fim: np.ndarray,
    ell_68: np.ndarray,
    ell_95: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    conditional_std: np.ndarray,
    marginal_std: np.ndarray,
    param_labels: tuple[str, str] = (r"$\theta_1$", r"$\theta_2$"),
    title: str = "Fisher Information Matrix (FIM) Summary",
) -> tuple[plt.Figure, np.ndarray]:
    """Publication 2-panel FIM report: confidence ellipses + conditional vs. marginal widths."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})
    th = np.asarray(theta_hat, dtype=float)
    min_loss = float(np.nanmin(LOSS))

    plot_cost_surface(P0, P1, LOSS, bestfit=th, ax=axes[0], labels=param_labels, title="1. FIM Ellipses vs. Exact Contours")
    axes[0].contour(
        P0, P1, LOSS - min_loss, levels=[0.5, 1.92], colors=PALETTE["model"],
        linewidths=1.8, linestyles=["-", "--"],
    )
    axes[0].plot([], [], color=PALETTE["model"], lw=1.8, label=r"Exact $\Delta L = 0.5$ (solid), $1.92$ (dashed)")
    if len(ell_68) > 0:
        axes[0].plot(ell_68[:, 0], ell_68[:, 1], color=PALETTE["fim"], lw=2.0, label=r"FIM ellipse ($\Delta L=0.5$)")
    if len(ell_95) > 0:
        axes[0].plot(ell_95[:, 0], ell_95[:, 1], color=PALETTE["fim"], lw=1.7, ls="--", label=r"FIM 95% marg. ($\Delta L=1.92$)")

    for lam, vec, lbl, col in zip(
        eigenvalues[:2],
        eigenvectors[:, :2].T,
        [r"Stiff $\mathbf{v}_1/\sqrt{\lambda_1}$", r"Sloppy $\mathbf{v}_2/\sqrt{\lambda_2}$"],
        ["#0f172a", "#2563eb"],
    ):
        if lam > 1e-12:
            step = vec / np.sqrt(lam)
            axes[0].annotate(
                "", xy=th + step, xytext=th,
                arrowprops={"arrowstyle": "->", "lw": 2.2, "color": col},
            )
            axes[0].plot([], [], color=col, lw=2.2, label=lbl)
    axes[0].legend(fontsize=8.0, loc="best")

    # Panel 2: Conditional vs Marginal 1-sigma widths + eigen-std bars
    cats = [
        f"Cond. {param_labels[0]}",
        f"Marg. {param_labels[0]}",
        f"Cond. {param_labels[1]}",
        f"Marg. {param_labels[1]}",
        r"Stiff $1/\sqrt{\lambda_1}$",
        r"Sloppy $1/\sqrt{\lambda_2}$",
    ]
    vals = [
        float(conditional_std[0]),
        float(marginal_std[0]),
        float(conditional_std[1]),
        float(marginal_std[1]),
        float(1.0 / np.sqrt(max(eigenvalues[0], 1e-15))),
        float(1.0 / np.sqrt(max(eigenvalues[1], 1e-15))),
    ]
    colors = [
        PALETTE["mcmc"], PALETTE["opt"], PALETTE["mcmc"], PALETTE["opt"], "#0f172a", "#2563eb"
    ]
    y_pos = np.arange(len(cats))
    axes[1].barh(y_pos, vals, color=colors, alpha=0.85, edgecolor="#172b4d", linewidth=0.5)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(cats)
    axes[1].invert_yaxis()
    axes[1].set_xlabel(r"$1\sigma$ Uncertainty Width")
    kappa = float(eigenvalues[0] / max(eigenvalues[1], 1e-15))
    denom_corr = np.sqrt(max(float(fim[0, 0] * fim[1, 1]), 1e-15))
    rho12 = float(np.clip(-fim[0, 1] / denom_corr, -1.0, 1.0))
    axes[1].set_title(rf"2. Local Widths ($\kappa={kappa:.1f},\; \rho_{{12}}={rho12:+.2f}$)")
    for yi, v in zip(y_pos, vals):
        if np.isfinite(v):
            axes[1].text(v * 1.02, yi, f"{v:.3f}", va="center", fontsize=8.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_delta_bands(
    t_eval: np.ndarray,
    mean: np.ndarray,
    conf_lower: np.ndarray,
    conf_upper: np.ndarray,
    pred_lower: np.ndarray,
    pred_upper: np.ndarray,
    t_data: np.ndarray | None = None,
    y_data: np.ndarray | None = None,
    sigma_data: np.ndarray | None = None,
    y_true: np.ndarray | None = None,
    stiff_std: np.ndarray | None = None,
    sloppy_std: np.ndarray | None = None,
    title: str = "Delta Method: Confidence vs. Prediction Bands",
) -> tuple[plt.Figure, np.ndarray]:
    """Publication Delta Method figure: nested confidence/prediction bands + optional eigen-share."""
    has_decomp = stiff_std is not None and sloppy_std is not None
    ncols = 2 if has_decomp else 1
    fig, axes_raw = plt.subplots(1, ncols, figsize=(12.6 if has_decomp else 7.2, 4.4))
    axes = np.atleast_1d(axes_raw)

    ax = axes[0]
    ax.fill_between(
        t_eval, pred_lower, pred_upper, color=PALETTE["bootstrap"], alpha=0.18,
        label=r"95% Prediction band (epistemic + $\sigma$)",
    )
    ax.fill_between(
        t_eval, conf_lower, conf_upper, color=PALETTE["fim"], alpha=0.32,
        label="95% Confidence band (epistemic curve)",
    )
    ax.plot(t_eval, mean, color=PALETTE["fim"], lw=2.0, label=r"Best fit $f(t;\hat{\theta})$")
    if y_true is not None:
        ax.plot(t_eval, y_true, "--", color="#172b4d", lw=1.4, label="True noiseless curve")
    if t_data is not None and y_data is not None:
        if sigma_data is not None:
            ax.errorbar(
                t_data, y_data, yerr=sigma_data, fmt="o", ms=4.8, capsize=2.5,
                color=PALETTE["data"], label=r"Data ($\pm\sigma$)", zorder=8,
            )
        else:
            ax.plot(t_data, y_data, "o", ms=4.8, color=PALETTE["data"], label="Data", zorder=8)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$y(t)$")
    ax.set_title("1. Epistemic Confidence vs. Total Prediction Band")
    ax.legend(fontsize=8.2)

    if has_decomp:
        assert stiff_std is not None and sloppy_std is not None
        ax2 = axes[1]
        tot_var = np.maximum(stiff_std**2 + sloppy_std**2, 1e-18)
        sloppy_share = 100.0 * (sloppy_std**2) / tot_var
        ax2.plot(t_eval, sloppy_std, color="#2563eb", lw=2.0, label=r"Sloppy mode $\sigma_{\mathrm{sloppy}}(t)$")
        ax2.plot(t_eval, stiff_std, color="#0f172a", lw=2.0, ls="--", label=r"Stiff mode $\sigma_{\mathrm{stiff}}(t)$")
        ax2.plot(t_eval, np.sqrt(tot_var), color=PALETTE["fim"], lw=1.8, alpha=0.8, label=r"Total epistemic $\sigma_{\mathrm{epi}}(t)$")
        ax2.set_xlabel(r"$t$")
        ax2.set_ylabel(r"Pointwise Epistemic Std $\sigma(t)$")
        ax2.set_title("2. Stiff vs. Sloppy Mode Contribution")
        ax2.legend(fontsize=8.2, loc="upper left")
        ax2_r = ax2.twinx()
        ax2_r.plot(t_eval, sloppy_share, color=PALETTE["opt"], lw=1.4, ls=":", label="Sloppy share (%)")
        ax2_r.set_ylabel("Sloppy Variance Share (%)", color=PALETTE["opt"])
        ax2_r.set_ylim(0, 105)
        ax2_r.spines["top"].set_visible(False)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_laplace_comparison(
    P0: np.ndarray,
    P1: np.ndarray,
    POST_LOSS: np.ndarray,
    theta_mle: Sequence[float],
    theta_map: Sequence[float],
    prior_mean: Sequence[float],
    prior_std: float,
    fim_ell: np.ndarray,
    laplace_ell: np.ndarray,
    laplace_std: Sequence[float],
    fim_std: Sequence[float],
    param_labels: tuple[str, str] = (r"$\theta_1$", r"$\theta_2$"),
    title: str = "Laplace Approximation: Prior Regularization & MAP Shift",
) -> tuple[plt.Figure, np.ndarray]:
    """Publication Laplace figure: 2-D prior/likelihood/MAP contours + 1-D marginal shrinkage."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.3, 1.0]})
    mle = np.asarray(theta_mle, dtype=float)
    mp = np.asarray(theta_map, dtype=float)
    pm = np.asarray(prior_mean, dtype=float)

    plot_cost_surface(P0, P1, POST_LOSS, bestfit=mle, ax=axes[0], labels=param_labels, title="1. Exact Posterior vs. Laplace & FIM")
    min_u = float(np.nanmin(POST_LOSS))
    axes[0].contour(P0, P1, POST_LOSS - min_u, levels=[1.92], colors=PALETTE["model"], linewidths=2.0, linestyles="--")
    axes[0].plot([], [], color=PALETTE["model"], lw=2.0, ls="--", label="Exact posterior contour (95% marg.)")
    if len(fim_ell) > 0:
        axes[0].plot(fim_ell[:, 0], fim_ell[:, 1], color=PALETTE["fim"], lw=1.8, label="FIM likelihood ellipse")
    if len(laplace_ell) > 0:
        axes[0].plot(laplace_ell[:, 0], laplace_ell[:, 1], color=PALETTE["mcmc"], lw=2.2, label="Laplace Gaussian ellipse")
    axes[0].scatter([pm[0]], [pm[1]], marker="^", s=75, color="#2563eb", zorder=11, label=r"Prior mean $\mu_0$")
    axes[0].scatter([mp[0]], [mp[1]], marker="D", s=55, color=PALETTE["mcmc"], edgecolor="#ffffff", zorder=11, label=r"MAP $\hat{\theta}_{\mathrm{MAP}}$")
    axes[0].annotate("", xy=mp, xytext=mle, arrowprops={"arrowstyle": "->", "lw": 2.0, "color": PALETTE["mcmc"]})
    axes[0].legend(fontsize=7.9, loc="best")

    # Panel 2: 1-D Marginal densities for parameter 0 (Prior vs FIM vs Laplace)
    span = max(3.6 * max(float(fim_std[0]), float(laplace_std[0]), 0.15), 1.5 * abs(mp[0] - mle[0]) + 0.4)
    center = 0.5 * (mle[0] + mp[0])
    x_grid = np.linspace(center - span, center + span, 240)
    axes[1].plot(x_grid, norm.pdf(x_grid, pm[0], prior_std), ls=":", lw=1.8, color="#2563eb", label=rf"Prior $\mathcal{{N}}(\mu_{{0,1}}, {prior_std:.2f}^2)$")
    axes[1].plot(x_grid, norm.pdf(x_grid, mle[0], float(fim_std[0])), ls="--", lw=1.8, color=PALETTE["fim"], label="Likelihood FIM marginal")
    axes[1].fill_between(x_grid, norm.pdf(x_grid, mp[0], float(laplace_std[0])), color=PALETTE["mcmc"], alpha=0.22)
    axes[1].plot(x_grid, norm.pdf(x_grid, mp[0], float(laplace_std[0])), lw=2.2, color=PALETTE["mcmc"], label="Laplace posterior marginal")
    axes[1].set_xlabel(param_labels[0])
    axes[1].set_ylabel("Marginal Density")
    axes[1].set_title(f"2. Marginal Prior-to-Posterior Update ({param_labels[0]})")
    axes[1].legend(fontsize=8.2)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_profile_likelihood(
    grid: np.ndarray,
    delta_loss: np.ndarray,
    quad_delta_loss: np.ndarray | None = None,
    estimate: float | None = None,
    ci_lower: float | None = None,
    ci_upper: float | None = None,
    threshold_95: float = 1.9207,
    threshold_68: float = 0.4945,
    xlabel: str = r"$\theta_i$",
    ylabel: str = r"$\Delta L_{\mathrm{PL}}$",
    status: str | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Publication 1-D Profile Likelihood figure with Wilks thresholds and quadratic reference."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.8, 4.3))

    ax.plot(grid, delta_loss, color=PALETTE["model"], lw=2.4, label="Exact Profile Likelihood")
    if quad_delta_loss is not None:
        ax.plot(grid, quad_delta_loss, "--", color=PALETTE["fim"], lw=1.8, label="Quadratic FIM / Delta")

    ax.axhline(threshold_95, color=PALETTE["opt"], ls="--", lw=1.4, label=rf"95% Wilks ($\Delta L={threshold_95:.2f}$)")
    ax.axhline(threshold_68, color=PALETTE["muted"], ls=":", lw=1.2, label=rf"68% Wilks ($\Delta L={threshold_68:.2f}$)")

    lo_fill = float(grid[0]) if ci_lower is None else ci_lower
    hi_fill = float(grid[-1]) if ci_upper is None else ci_upper
    ax.axvspan(lo_fill, hi_fill, color=PALETTE["model"], alpha=0.11, label="95% Profile CI")
    if ci_lower is not None:
        ax.axvline(ci_lower, color=PALETTE["model"], lw=1.1, ls="-.")
    if ci_upper is not None:
        ax.axvline(ci_upper, color=PALETTE["model"], lw=1.1, ls="-.")
    if estimate is not None:
        ax.plot(estimate, 0.0, "o", color=PALETTE["opt"], markeredgecolor="#172b4d", ms=6.5, zorder=8, label="MLE")

    ymax = max(threshold_95 * 2.4, min(float(np.nanpercentile(delta_loss, 95)) * 1.15, threshold_95 * 4.2))
    ax.set_ylim(-0.15, ymax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        full_title = f"{title} [{status.replace('_', ' ')}]" if status else title
        ax.set_title(full_title)
    ax.legend(fontsize=8.2, loc="upper center")
    return ax


def plot_bootstrap_summary(
    theta_samples: np.ndarray,
    theta_hat: Sequence[float],
    t_eval: np.ndarray,
    pred_samples: np.ndarray,
    t_data: np.ndarray,
    y_data: np.ndarray,
    sigma_data: np.ndarray | None = None,
    y_true: np.ndarray | None = None,
    fim_ell: np.ndarray | None = None,
    param_labels: tuple[str, str] = (r"$\theta_1$", r"$\theta_2$"),
    confidence: float = 0.95,
    title: str = "Bootstrap Parameter Cloud & Prediction Band",
) -> tuple[plt.Figure, np.ndarray]:
    """Publication 2-panel Bootstrap figure: parameter refit cloud + spaghetti prediction bands."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    alpha = 1.0 - confidence
    pct = int(round(confidence * 100))

    # Left: Parameter space scatter + quantiles
    axes[0].scatter(
        theta_samples[:, 0], theta_samples[:, 1], s=18, alpha=0.45,
        color=PALETTE["bootstrap"], edgecolor="none", label=f"Bootstrap refits (B={len(theta_samples)})",
    )
    if fim_ell is not None and len(fim_ell) > 0:
        axes[0].plot(fim_ell[:, 0], fim_ell[:, 1], "--", color=PALETTE["fim"], lw=1.8, label=f"{pct}% FIM ellipse")
    axes[0].plot(
        theta_hat[0], theta_hat[1], "o", color=PALETTE["opt"], markeredgecolor="#172b4d",
        ms=7.5, zorder=9, label=r"Original fit $\hat{\theta}$",
    )
    axes[0].set_xlabel(param_labels[0])
    axes[0].set_ylabel(param_labels[1])
    axes[0].set_title("1. Bootstrap Refit Cloud in Parameter Space")
    axes[0].legend(fontsize=8.3)

    # Right: Spaghetti curves + 68% and confidence bands
    for row in pred_samples[: min(30, len(pred_samples))]:
        axes[1].plot(t_eval, row, color=PALETTE["bootstrap"], lw=0.7, alpha=0.18)
    lo_outer = np.quantile(pred_samples, 0.5 * alpha, axis=0)
    hi_outer = np.quantile(pred_samples, 1.0 - 0.5 * alpha, axis=0)
    lo_68 = np.quantile(pred_samples, 0.16, axis=0)
    hi_68 = np.quantile(pred_samples, 0.84, axis=0)
    mean_pred = np.mean(pred_samples, axis=0)

    axes[1].fill_between(
        t_eval, lo_68, hi_68, color=PALETTE["bootstrap"], alpha=0.28, label="68% Bootstrap band"
    )
    plot_prediction_band(
        t_eval, mean_pred, lo_outer, hi_outer,
        t_data=t_data, y_data=y_data, sigma_data=sigma_data, y_true=y_true,
        color=PALETTE["bootstrap"], label="Bootstrap mean", band_label=f"{pct}% Bootstrap band",
        ax=axes[1], title="2. Spaghetti Ensemble & Prediction Band",
    )

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_mcmc_diagnostics(
    chains: np.ndarray,
    burnin: int,
    acf_curve: np.ndarray,
    tau_int: float,
    ess: Sequence[float],
    rhat_multi: float,
    acceptance_rate: float,
    param_idx: int = 0,
    param_label: str = r"$\theta_1$",
    title: str = "MCMC Convergence & Mixing Diagnostics",
) -> tuple[plt.Figure, np.ndarray]:
    """Standard Bayesian MCMC diagnostic report: trace + MSER burn-in and ACF + ESS/R-hat."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]})
    n_walkers, n_steps, _ = chains.shape

    for w in range(min(n_walkers, 8)):
        axes[0].plot(chains[w, :, param_idx], lw=0.8, alpha=0.58)
    axes[0].axvline(burnin, color=PALETTE["residual"], ls="--", lw=1.8, label=f"MSER burn-in = {burnin}")
    axes[0].axvspan(0, burnin, color=PALETTE["residual"], alpha=0.07)
    axes[0].set_xlabel("MCMC Step")
    axes[0].set_ylabel(param_label)
    axes[0].set_title(f"1. Multi-Walker Trace ({n_walkers} chains, {n_steps} steps)")
    axes[0].legend(fontsize=8.4, loc="upper right")

    lags = np.arange(len(acf_curve))
    axes[1].plot(lags, acf_curve, color=PALETTE["model"], lw=2.2, label=r"Mean ACF $c(\tau)$")
    axes[1].axhline(0.0, color="#172b4d", lw=0.9, ls=":")
    axes[1].axhline(0.1, color=PALETTE["opt"], lw=1.0, ls="--", label="0.1 decorrelation ref.")
    axes[1].set_xlabel(r"Lag $\tau$")
    axes[1].set_ylabel(r"Autocorrelation $c(\tau)$")
    axes[1].set_title(rf"2. Mixing ($\tau_{{\mathrm{{int}}}}={tau_int:.1f}$)")

    summary_txt = (
        f"Accept = {acceptance_rate * 100:.1f}%\n"
        f"ESS = ({ess[0]:.0f}, {ess[1]:.0f})\n"
        rf"$\hat{{R}}^p$ = {rhat_multi:.3f}"
    )
    axes[1].text(
        0.96, 0.94, summary_txt, transform=axes[1].transAxes,
        ha="right", va="top", fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    axes[1].legend(fontsize=8.2, loc="lower right")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_posterior_corner(
    samples: np.ndarray,
    param_labels: Sequence[str] = (r"$\theta_1$", r"$\theta_2$"),
    truths: Sequence[float] | None = None,
    color: str = PALETTE["mcmc"],
    title: str = "Posterior Corner Plot (Median & 68%/95% Credible Intervals)",
) -> tuple[plt.Figure, np.ndarray]:
    """Publication-ready corner/pair plot with 1-D asymmetric median^{+}_{-} credible titles."""
    arr = np.asarray(samples, dtype=float)
    ndim = arr.shape[1]
    fig, axes = plt.subplots(ndim, ndim, figsize=(3.3 * ndim, 3.1 * ndim))
    axes = np.atleast_2d(axes)

    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                col = arr[:, i]
                q025, q16, q50, q84, q975 = np.quantile(col, [0.025, 0.16, 0.50, 0.84, 0.975])
                ax.hist(col, bins=32, density=True, color=color, alpha=0.35, edgecolor=color, lw=0.8)
                ax.axvline(q50, color=color, lw=1.8)
                ax.axvline(q16, color=color, lw=1.1, ls="--")
                ax.axvline(q84, color=color, lw=1.1, ls="--")
                ax.axvline(q025, color=color, lw=0.9, ls=":")
                ax.axvline(q975, color=color, lw=0.9, ls=":")
                if truths is not None:
                    ax.axvline(truths[i], color=PALETTE["opt"], lw=1.6)
                ax.set_yticks([])
                ax.set_title(
                    f"{param_labels[i]} = ${q50:.2f}^{{+{q84 - q50:.2f}}}_{{-{q50 - q16:.2f}}}$",
                    fontsize=9.8,
                )
            else:
                ax.scatter(arr[:, j], arr[:, i], s=8, alpha=0.32, color=color, edgecolor="none")
                if truths is not None:
                    ax.axvline(truths[j], color=PALETTE["opt"], lw=1.1, alpha=0.85)
                    ax.axhline(truths[i], color=PALETTE["opt"], lw=1.1, alpha=0.85)
                    ax.plot(truths[j], truths[i], "o", color=PALETTE["opt"], markeredgecolor="#172b4d", ms=5.5)
            if i == ndim - 1:
                ax.set_xlabel(param_labels[j])
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(param_labels[i])
            elif i != j:
                ax.set_yticklabels([])

    fig.suptitle(title, fontsize=12.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig, axes


def plot_tempering_summary(
    t_grid: np.ndarray,
    cold_preds: np.ndarray,
    temp_preds: np.ndarray,
    t_data: np.ndarray,
    y_data: np.ndarray,
    sigma_data: np.ndarray,
    y_true: np.ndarray,
    temp_star: float,
    title: str = "Model Inadequacy: Standard T=1 vs. Tempered T* Posterior Bands",
) -> tuple[plt.Figure, np.ndarray]:
    """Side-by-side T=1 vs. Tempered T* posterior predictive comparison on identical y-scale."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.3), sharey=True)
    panels = [
        (axes[0], cold_preds, PALETTE["fim"], r"Standard Bayes ($T = 1.0$)"),
        (axes[1], temp_preds, PALETTE["model"], rf"Tempered Posterior ($T^* = {temp_star:.1f}$)"),
    ]
    for ax, preds, col, lbl in panels:
        lo, hi = np.quantile(preds, [0.025, 0.975], axis=0)
        mu = np.mean(preds, axis=0)
        cov = float(np.mean((y_true >= lo) & (y_true <= hi))) * 100.0
        for row in preds[: min(20, len(preds))]:
            ax.plot(t_grid, row, color=col, lw=0.7, alpha=0.16)
        plot_prediction_band(
            t_grid, mu, lo, hi,
            t_data=t_data, y_data=y_data, sigma_data=sigma_data, y_true=y_true,
            color=col, label="Posterior mean", band_label="95% CrI",
            ax=ax, title=f"{lbl} — Curve Coverage: {cov:.0f}%",
        )
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_interval_forest(
    labels: Sequence[str],
    estimates: Sequence[float],
    ci_lower: Sequence[float | None],
    ci_upper: Sequence[float | None],
    truth: float | None = None,
    xlabel: str = "Value",
    title: str = "Side-by-Side 95% Interval Comparison",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Publication forest/whisker plot comparing point estimates and intervals across methods."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7.6, max(2.8, 0.52 * len(labels) + 1.0)))

    colors = [
        PALETTE["fim"], PALETTE["mcmc"], PALETTE["model"],
        PALETTE["bootstrap"], PALETTE["opt"], PALETTE["accent"], PALETTE["profile"],
    ]
    y_pos = np.arange(len(labels))
    for idx, (est, lo, hi) in enumerate(zip(estimates, ci_lower, ci_upper)):
        c = colors[idx % len(colors)]
        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            ax.errorbar(
                est, idx, xerr=[[est - lo], [hi - est]], fmt="o", color=c,
                ecolor=c, elinewidth=2.3, capsize=4.5, ms=6.5, zorder=5,
            )
        else:
            ax.plot(est, idx, "o", color=c, ms=6.5, zorder=5)
            ax.annotate("open bound", (est, idx), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8.2, color=PALETTE["residual"])

    if truth is not None and np.isfinite(truth):
        ax.axvline(truth, color="#172b4d", ls="--", lw=1.4, label=f"Reference ({truth:.3f})")
        ax.legend(fontsize=8.4, loc="best")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    return ax
