"""Shared matplotlib styling and scientific plotting helpers aligned with Model Manifold Lab."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np

# Palette directly matching Model Manifold Lab design tokens
PALETTE = {
    "model": "#0f766e",
    "data": "#c2410c",
    "residual": "#dc2626",
    "opt": "#d97706",
    "fim": "#db2777",
    "profile": "#4f46e5",
    "bootstrap": "#0284c7",
    "mcmc": "#7c3aed",
    "gp": "#059669",
    "distance": "#b45309",
    "conformal": "#0f172a",
    "accent": "#356ba3",
    "muted": "#56616c",
}


def apply_tutorial_style() -> None:
    """Apply clean, publication-grade matplotlib defaults for all notebooks."""
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#c0c8d2",
        "axes.labelcolor": "#172b4d",
        "xtick.color": "#343c46",
        "ytick.color": "#343c46",
        "axes.grid": True,
        "grid.color": "#e5e7eb",
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#d9dee3",
    })


def plot_cost_surface(
    P0: np.ndarray,
    P1: np.ndarray,
    COST: np.ndarray,
    bestfit: Sequence[float] | None = None,
    ax: plt.Axes | None = None,
    labels: tuple[str, str] = (r"$\theta_1$", r"$\theta_2$"),
    title: str | None = None,
) -> plt.Axes:
    """Plot a perceptual log-scaled 2-D least-squares cost landscape."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 5.0))
    c_min = float(np.nanmin(COST))
    shifted = np.maximum(COST - c_min, 0.0)
    scale = max(float(np.percentile(shifted, 95)) * 0.08, 1e-3)
    perceptual = np.log1p(shifted / scale)
    im = ax.contourf(P0, P1, perceptual, levels=22, cmap="viridis_r")
    ax.contour(P0, P1, shifted, levels=np.geomspace(1e-2, max(float(np.max(shifted)), 1.0), 10),
               colors="#172b4d", linewidths=0.55, alpha=0.4)
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"$\log(1 + \Delta C / s)$")
    if bestfit is not None:
        ax.plot(bestfit[0], bestfit[1], "o", color=PALETTE["opt"], markeredgecolor="#172b4d",
                ms=7, zorder=10, label=r"Best fit $\hat{\theta}$")
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    if title:
        ax.set_title(title)
    return ax


def plot_prediction_band(
    t_grid: np.ndarray,
    mean: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    t_data: np.ndarray | None = None,
    y_data: np.ndarray | None = None,
    sigma_data: np.ndarray | None = None,
    y_true: np.ndarray | None = None,
    color: str = PALETTE["model"],
    label: str = "Prediction",
    band_label: str = "95% interval",
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Plot mean prediction curve, uncertainty band, and observed/true data."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.fill_between(t_grid, lower, upper, color=color, alpha=0.22, label=band_label)
    ax.plot(t_grid, mean, color=color, lw=2.0, label=label)
    if y_true is not None:
        ax.plot(t_grid, y_true, "--", color="#172b4d", lw=1.3, alpha=0.85, label="True signal")
    if t_data is not None and y_data is not None:
        if sigma_data is not None:
            ax.errorbar(
                t_data, y_data, yerr=sigma_data, fmt="o", color=PALETTE["data"],
                ecolor=PALETTE["data"], elinewidth=1.1, capsize=2.5, ms=4.5, zorder=8,
                label=r"Data ($\pm\sigma$)",
            )
        else:
            ax.plot(t_data, y_data, "o", color=PALETTE["data"], ms=4.5, zorder=8, label="Data")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$y(t)$")
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8.8)
    return ax


def plot_calibration_diagram(
    results: dict[str, tuple[np.ndarray, np.ndarray, float]],
    ax: plt.Axes | None = None,
    title: str = "UQ Reliability / Calibration Diagram",
) -> plt.Axes:
    """Plot nominal vs. observed coverage curves against the ideal diagonal."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.7, label="Ideal calibration")
    color_cycle = [
        PALETTE["fim"], PALETTE["bootstrap"], PALETTE["mcmc"],
        PALETTE["gp"], PALETTE["distance"], PALETTE["conformal"], PALETTE["profile"],
    ]
    for idx, (name, (nom, obs, area)) in enumerate(results.items()):
        c = color_cycle[idx % len(color_cycle)]
        ax.plot(nom, obs, "-o", ms=3.5, lw=1.8, color=c, label=f"{name} (MA={area:.3f})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Nominal confidence level")
    ax.set_ylabel("Empirical coverage")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=8.5, loc="lower right")
    return ax
