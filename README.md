# Uncertainty Quantification Tutorial & Lab

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks)

Interactive scientific tutorials, a reusable Python UQ package (`uq_tutorial`), and a browser-based **Uncertainty Quantification Lab** web application for learning how uncertainty propagates from data to parameters, predictions, and calibrated confidence intervals.

> *"Any measurement that you make without the knowledge of its uncertainty is completely meaningless."* — W. Lewin
>
> *"No forecast is complete without an estimate of its uncertainty."* — Tennekes et al. (1986)
>
> *"Unknown uncertainty is worse than a large uncertainty."* — V. Bulatov (2019)

**Interactive Webapp (GitHub Pages):** <https://yonatank93.github.io/UQ_tutorial/>
**Companion Geometry App:** [Model Manifold Lab](https://yonatank93.github.io/model-manifold-lab/)

All canonical models (**Linear**, **Rational**, and **Sum of Two Exponentials**) and information-geometry conventions are shared directly with **Model Manifold Lab** across both the Python tutorials and the web application.

---

## Curriculum Overview

### Jupyter Notebooks ([`notebooks/`](./notebooks/))

Each method-introducing module section and part has its own dedicated, self-contained notebook showing **(1) step-by-step NumPy/SciPy implementation**, **(2) publication-grade result presentation** using `uq_tutorial.plotting`, and **(3) deeper numerical explorations** beyond the interactive webapp. *(Legacy monolithic notebooks from the earlier draft layout are kept in [`notebooks/archive/`](./notebooks/archive/).)*

| Module / Part | Notebook | Binder | Practical Implementation & Deep-Dive Highlights |
| :--- | :--- | :-: | :--- |
| **M1 · S1** | [M1_S1_uncertainty_propagation.ipynb](./notebooks/M1_S1_uncertainty_propagation.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M1_S1_uncertainty_propagation.ipynb) | Box-constrained NLS (`least_squares`), Monte Carlo propagation ($y \to \hat{\boldsymbol{\theta}} \to \hat{y}$), skewness/kurtosis vs. $\sigma$, and exact Raw $\leftrightarrow$ Log prediction invariance |
| **M1 · S2–S3** | [M1_S2_S3_variance_and_inadequacy.ipynb](./notebooks/M1_S2_S3_variance_and_inadequacy.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M1_S2_S3_variance_and_inadequacy.ipynb) | Empirical 3-way MSPE decomposition (aleatoric / epistemic / bias) vs. $M$, the Large-$M$ Trap, and residual early-warning diagnostics ($\chi^2/\mathrm{dof}$ & lag-1 autocorrelation) |
| **M1 · S4** | [M1_S4_noise_diagnostics_and_remedies.ipynb](./notebooks/M1_S4_noise_diagnostics_and_remedies.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M1_S4_noise_diagnostics_and_remedies.ipynb) | Residual & Q–Q diagnostics, **Iteratively Reweighted Least Squares (WLS)** for heteroscedasticity, and **Soft-$L_1$ / Student-$t$ MLE** for heavy-tailed outliers |
| **M2 · P1A** | [M2_P1A_fisher_information.ipynb](./notebooks/M2_P1A_fisher_information.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P1A_fisher_information.ipynb) | Residual Jacobian & FIM $\mathcal{I} = J_r^T J_r$, stiff/sloppy eigenmodes, conditional vs. marginal widths, Raw $\leftrightarrow$ Log metric transform $\tilde{\mathcal{I}} = T^T\mathcal{I}T$, exact full Hessian vs. Gauss–Newton, fold singularity |
| **M2 · P1B** | [M2_P1B_delta_method.ipynb](./notebooks/M2_P1B_delta_method.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P1B_delta_method.ipynb) | Forward propagation $\mathbf{j}(t)^T\mathcal{I}^{-1}\mathbf{j}(t)$, nested confidence vs. prediction bands, stiff/sloppy variance share, and **Log-Response Delta** for positivity-safe extrapolation |
| **M2 · P1C** | [M2_P1C_laplace_approximation.ipynb](./notebooks/M2_P1C_laplace_approximation.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P1C_laplace_approximation.ipynb) | MAP optimization + $\mathcal{H}_{\mathrm{MAP}} = \mathcal{I} + \Sigma_0^{-1}$, prior regularization, exact 2-D quadrature KL divergence, and **Laplace Bayesian Model Evidence** ($\ln Z$) |
| **M2 · P2A** | [M2_P2A_parameter_profile_likelihood.ipynb](./notebooks/M2_P2A_parameter_profile_likelihood.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P2A_parameter_profile_likelihood.ipynb) | Warm-started 1-D nuisance minimization, Wilks' $\chi^2_1$ CIs, structural vs. practical identifiability, numerical proof of Raw $\leftrightarrow$ Log equivariance, and finite-sample coverage check |
| **M2 · P2B** | [M2_P2B_prediction_profile_likelihood.ipynb](./notebooks/M2_P2B_prediction_profile_likelihood.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P2B_prediction_profile_likelihood.ipynb) | Equality-constrained `SLSQP` Prediction Profile Likelihood, warm-start vs. cold-start smoothness, and full nonlinear PPL bands under unidentifiable parameters |
| **M2 · P3A** | [M2_P3A_bootstrap_ensembles.ipynb](./notebooks/M2_P3A_bootstrap_ensembles.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P3A_bootstrap_ensembles.ipynb) | From-scratch Parametric, Residual (DoF-adjusted), and Pairs bootstrap loops; Percentile, Basic, and jackknife **BCa** intervals; tail stability vs. replicate count $B$ |
| **M2 · P3B** | [M2_P3B_bootstrap_stress_and_block.ipynb](./notebooks/M2_P3B_bootstrap_stress_and_block.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P3B_bootstrap_stress_and_block.ipynb) | 5-regime stress test (Well-Specified, Inadequacy, Heteroscedastic, Heavy-Tailed, AR(1) Correlated) + **Moving-Block Bootstrap** mitigation experiment |
| **M2 · P4A** | [M2_P4A_metropolis_hastings.ipynb](./notebooks/M2_P4A_metropolis_hastings.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P4A_metropolis_hastings.ipynb) | Multi-chain Random-Walk MH, MSER-5 burn-in, ACF/ESS, Brooks–Gelman $\hat{R}^p$, corner plots, and inverted-U step-size tuning sweep |
| **M2 · P4B** | [M2_P4B_affine_invariant_ensemble.ipynb](./notebooks/M2_P4B_affine_invariant_ensemble.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P4B_affine_invariant_ensemble.ipynb) | Red–black Goodman–Weare (2010) stretch moves ($Z^{P-1}$ Jacobian), `emcee` cross-check, and direct affine-invariance benchmark up to aspect ratio $\kappa = 400$ |
| **M2 · P4C** | [M2_P4C_hamiltonian_monte_carlo.ipynb](./notebooks/M2_P4C_hamiltonian_monte_carlo.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P4C_hamiltonian_monte_carlo.ipynb) | Symplectic Leapfrog HMC, 2nd-order energy scaling ($\langle|\Delta H|\rangle \propto \varepsilon^2$), and **mass-matrix preconditioning** ($M = \mathcal{H}_{\mathrm{MAP}}$) |
| **M2 · P4D** | [M2_P4D_parallel_tempering_and_inadequacy.ipynb](./notebooks/M2_P4D_parallel_tempering_and_inadequacy.ipynb) | [Launch](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main?urlpath=lab/tree/notebooks/M2_P4D_parallel_tempering_and_inadequacy.ipynb) | Replica-exchange Parallel Tempering across Two-Exponential twin modes + Model Inadequacy tempering comparing $T_{\mathrm{dof}} = \chi^2/(M-P)$ vs. Sethna's $T^* = \chi^2/P$ as $M$ grows |

### Interactive Webapp: Uncertainty Quantification Lab ([`webapp/`](./webapp/))

Styled after **Model Manifold Lab** (React 19 + TypeScript + Vite + Zustand + KaTeX + Three.js, light/dark themes, zero-scroll subpage decks, hash deep-linking, and `? Guide` modals). Currently published modules:
1. **Module 1 · Foundations & Propagation (4 Sections)** — 3-D model manifold & Monte Carlo propagation (`1`), Aleatoric vs. Epistemic scaling (`2`), Model Inadequacy & Large-$M$ Trap (`3`), and Broken Noise Assumptions (`4`).
2. **Module 2 · Parametric Uncertainty Quantification (5 Parts · 12 Sections)** — **Part 1** Local Analytical UQ (`1A` FIM, `1B` Delta Method, `1C` Laplace), **Part 2** Profile Likelihood (`2A` Parameter Profile, `2B` Prediction Profile), **Part 3** Bootstrapping (`3A` Ensembles, `3B` Stress-Testing), **Part 4** Bayesian Sampling (`4A` MH & Diagnostics, `4B` Affine-Invariant Ensemble, `4C` HMC, `4D` Parallel Tempering & $T^*$), and **Part 5** Head-to-Head Parametric Comparison (`5`).
*(Future modules 3+ covering Gaussian Processes, Distance UQ, Conformal Prediction, and Calibration are in progress.)*

---

## Repository Structure

```text
UQ_tutorial/
├── src/uq_tutorial/         # Installable Python UQ package
│   ├── models/              # Canonical Linear, Rational, Exponential models + benchmark generator
│   ├── core/                # Box-constrained nonlinear least-squares fitting & cost grids
│   ├── methods/             # fim, profile_likelihood, bootstrap, mcmc, gp, distance, conformal
│   ├── diagnostics/         # equilibration (MSER), autocorrelation/ESS, convergence (R-hat), calibration
│   └── plotting/            # Publication styling & reusable reporting helpers (tables, diagnostics, corner, forest)
├── notebooks/               # Method-indexed Jupyter notebooks (M1_S1..M2_P4D) with executed outputs + archive/
├── binder/                  # repo2docker / MyBinder runtime, requirements, and postBuild config
├── tests/                   # Pytest verification suite for models, methods, diagnostics, and plotting
├── webapp/                  # Standalone static React + TypeScript Uncertainty Quantification Lab
├── .github/workflows/       # Python CI (ruff + pytest) and GitHub Pages webapp deployment
├── pyproject.toml           # Python package metadata & tooling config
└── requirements.txt         # Binder-compatible Python dependency list
```

---

## Getting Started

### Running the Python Package & Notebooks

1. **Binder (zero local install):** Click the Binder badge at the top of this page.
2. **GitHub Codespaces:** Open a Codespace from the repository's **Code → Codespaces** menu.
3. **Local installation:**

```bash
git clone https://github.com/yonatank93/UQ_tutorial.git
cd UQ_tutorial
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,notebooks]"
pytest
jupyter lab notebooks/
```

### Running Uncertainty Quantification Lab Locally

```bash
cd webapp
npm install
npm test            # Run pure-TS math & SSR tests (Vitest)
npm run typecheck   # Strict TypeScript check
npm run dev         # Start local Vite dev server
npm run build       # Production build (dist/)
```

---

## Contributing & Contact

To contribute, fork the repository, create a feature branch, run `pytest` and `npm --prefix webapp test`, and open a pull request.

**Contact:** Yonatan Kurniawan (kurniawanyo@outlook.com)
