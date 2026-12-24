# Uncertainty Quantification Tutorial & Lab

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/yonatank93/UQ_tutorial/main)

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

| # | Notebook | Methods & Key Concepts |
| :-: | :--- | :--- |
| `00` | [00_introduction_and_propagation.ipynb](./notebooks/00_introduction_and_propagation.ipynb) | Information geometry, 3-D model manifold, aleatoric vs. epistemic vs. model-inadequacy uncertainty, Monte Carlo propagation |
| `01` | [01_local_uq_fim_delta_laplace.ipynb](./notebooks/01_local_uq_fim_delta_laplace.ipynb) | Fisher Information Matrix (FIM), stiff/sloppy eigenmodes, conditional vs. marginalized widths, **Delta Method** prediction bands, **Laplace Approximation**, fold singularities |
| `02` | [02_profile_likelihood_and_identifiability.ipynb](./notebooks/02_profile_likelihood_and_identifiability.ipynb) | Parameter **Profile Likelihood**, Wilks' $\chi^2$ threshold, structural vs. practical unidentifiability, **Prediction Profile Likelihood** |
| `03` | [03_bootstrapping_and_resampling.ipynb](./notebooks/03_bootstrapping_and_resampling.ipynb) | **Parametric**, **Residual**, and **Pairs (Case) Bootstrap**, percentile/basic intervals, stress-testing misspecification & heavy tails |
| `04` | [04_bayesian_mcmc_and_tempering.ipynb](./notebooks/04_bayesian_mcmc_and_tempering.ipynb) | **Metropolis–Hastings**, **Affine-Invariant Ensemble MCMC**, **Hamiltonian Monte Carlo (HMC)**, MSER burn-in, ACF/ESS, Brooks–Gelman $\hat{R}^p$ & split-$\hat{R}$, **Parallel Tempering**, and **Tempered Posteriors** ($T^*$) for model inadequacy |
| `05` | [05_gaussian_processes_and_distance_uq.ipynb](./notebooks/05_gaussian_processes_and_distance_uq.ipynb) | **Gaussian Process Regression** (RBF, Matérn-3/2, Matérn-5/2) across gaps/extrapolation, **Feature-Space Distance UQ** ($k$-NN, Mahalanobis, RBF) & NLL distance-to-error calibration |
| `06` | [06_conformal_prediction.ipynb](./notebooks/06_conformal_prediction.ipynb) | Distribution-free **Split Conformal** & **Adaptive (Locally-Weighted) Conformal Prediction**, finite-sample coverage guarantees, exchangeability breakdown under covariate shift |
| `07` | [07_calibration_and_method_comparison.ipynb](./notebooks/07_calibration_and_method_comparison.ipynb) | **UQ Calibration Capstone**: empirical coverage, sharpness, reliability curves, miscalibration area, NLL, CRPS, and head-to-head comparison across stress regimes |

### Interactive Webapp: Uncertainty Quantification Lab ([`webapp/`](./webapp/))

Styled after **Model Manifold Lab** (React 19 + TypeScript + Vite + Zustand + KaTeX + Three.js, light/dark themes, 16:9 zero-scroll subpage decks, hash deep-linking, and `? Guide` modals) with 7 interactive modules mirroring the notebooks:
1. **Foundations & Propagation** — 3-D model manifold + Monte Carlo data-to-parameter propagation & sources of uncertainty
2. **Local UQ** — FIM ellipses, Delta Method probe $t^*$, and Bayesian Laplace MAP shift
3. **Profile Likelihood** — Interactive valley-ridge scrubber, identifiability classifier, and Prediction Profile Likelihood
4. **Bootstrapping & Resampling** — Parametric vs. Residual vs. Pairs ensembles and misspecification stress tests
5. **Bayesian MCMC, HMC & Tempering** — Live MH / Ensemble / HMC diagnostics (MSER, ACF, ESS, $\hat{R}^p$) + Parallel Tempering & Model Inadequacy temperature $T^*$
6. **GP & Feature-Space Distance UQ** — Click-to-add-data Gaussian Process playground + feature-space distance calibration
7. **Conformal Prediction & Calibration Arena** — Split vs. Adaptive Conformal coverage simulator + 6-method Head-to-Head Calibration Arena

---

## Repository Structure

```text
UQ_tutorial/
├── src/uq_tutorial/         # Installable Python UQ package
│   ├── models/              # Canonical Linear, Rational, Exponential models + benchmark generator
│   ├── core/                # Box-constrained nonlinear least-squares fitting & cost grids
│   ├── methods/             # fim, profile_likelihood, bootstrap, mcmc, gp, distance, conformal
│   ├── diagnostics/         # equilibration (MSER), autocorrelation/ESS, convergence (R-hat), calibration
│   └── plotting/            # Consistent scientific matplotlib helpers
├── notebooks/               # Ordered Jupyter notebooks (00 through 07) with executed outputs
├── tests/                   # Pytest verification suite for models, methods, and diagnostics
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
