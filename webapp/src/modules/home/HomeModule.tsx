import type { MouseEvent } from 'react';
import { ThemeToggle } from '../../components/layout/ThemeToggle';
import { formatLocationHash } from '../../state/hashRouting';
import { ACTIVE_MODULES } from '../registry';
import type { ActiveModuleId, ModuleTabId } from '../types';

export interface HomeModuleProps {
  readonly onOpenModule: (tab: ModuleTabId) => void;
}

interface ReferenceItem {
  readonly id: string;
  readonly title: string;
  readonly authors: string;
  readonly venue: string;
  readonly year: number;
  readonly url: string;
  readonly linkLabel: 'DOI' | 'arXiv';
  readonly summary: string;
}

const UQ_REFERENCES: readonly ReferenceItem[] = [
  {
    id: 'transtrum-2011',
    title: 'Geometry of Nonlinear Least Squares with Applications to Sloppy Models and Optimization',
    authors: 'M. K. Transtrum, B. B. Machta, and J. P. Sethna',
    venue: 'Physical Review E 83, 036701',
    year: 2011,
    url: 'https://doi.org/10.1103/PhysRevE.83.036701',
    linkLabel: 'DOI',
    summary: 'Connects Fisher information, model manifolds, and nonlinear curvature governing parametric uncertainty.',
  },
  {
    id: 'raue-2009',
    title: 'Structural and Practical Identifiability Analysis of Partially Observed Dynamical Models by Exploiting the Profile Likelihood',
    authors: 'A. Raue, C. Kreutz, T. Maiwald, J. Bachmann, M. Schilling, U. Klingmüller, and J. Timmer',
    venue: 'Bioinformatics 25(15), 1923–1929',
    year: 2009,
    url: 'https://doi.org/10.1093/bioinformatics/btp358',
    linkLabel: 'DOI',
    summary: 'Establishes parameter profile likelihood as a unified diagnostic for nonlinear CIs and identifiability.',
  },
  {
    id: 'kreutz-2012',
    title: 'Likelihood Based Observability Analysis and Confidence Intervals for Predictions of Dynamic Models',
    authors: 'C. Kreutz, A. Raue, and J. Timmer',
    venue: 'BMC Systems Biology 6, 120',
    year: 2012,
    url: 'https://doi.org/10.1186/1752-0509-6-120',
    linkLabel: 'DOI',
    summary: 'Introduces prediction profile likelihood for exact nonlinear predictive bounds under parameter sloppiness.',
  },
  {
    id: 'efron-1979',
    title: 'Bootstrap Methods: Another Look at the Jackknife',
    authors: 'B. Efron',
    venue: 'The Annals of Statistics 7(1), 1–26',
    year: 1979,
    url: 'https://doi.org/10.1214/aos/1176344552',
    linkLabel: 'DOI',
    summary: 'Foundational resampling framework replacing analytical error approximations with empirical refit distributions.',
  },
  {
    id: 'brooks-gelman-1998',
    title: 'General Methods for Monitoring Convergence of Iterative Simulations',
    authors: 'S. P. Brooks and A. Gelman',
    venue: 'Journal of Computational and Graphical Statistics 7(4), 434–455',
    year: 1998,
    url: 'https://doi.org/10.1080/10618600.1998.10474787',
    linkLabel: 'DOI',
    summary: 'Develops the multivariate potential scale reduction factor (R-hat) for monitoring MCMC stationarity.',
  },
  {
    id: 'frederiksen-2004',
    title: 'Bayesian Ensemble Approach to Error Estimation of Interatomic Potentials',
    authors: 'S. L. Frederiksen, K. W. Jacobsen, K. S. Brown, and J. P. Sethna',
    venue: 'Physical Review Letters 93, 165501',
    year: 2004,
    url: 'https://doi.org/10.1103/PhysRevLett.93.165501',
    linkLabel: 'DOI',
    summary: 'Introduces tempered Bayesian ensembles with sampling temperature T to capture systematic model inadequacy.',
  },
  {
    id: 'goodman-weare-2010',
    title: 'Ensemble Samplers with Affine Invariance',
    authors: 'J. Goodman and J. Weare',
    venue: 'Communications in Applied Mathematics and Computational Science 5(1), 65–80',
    year: 2010,
    url: 'https://doi.org/10.2140/camcos.2010.5.65',
    linkLabel: 'DOI',
    summary: 'Introduces the gradient-free stretch-move ensemble sampler whose mixing speed is invariant under linear parameter rescaling.',
  },
  {
    id: 'rasmussen-2006',
    title: 'Gaussian Processes for Machine Learning',
    authors: 'C. E. Rasmussen and C. K. I. Williams',
    venue: 'MIT Press',
    year: 2006,
    url: 'https://doi.org/10.7551/mitpress/3206.001.0001',
    linkLabel: 'DOI',
    summary: 'Definitive reference on nonparametric Bayesian regression with exact epistemic and aleatoric variance.',
  },
  {
    id: 'janet-2019',
    title: 'A Quantitative Uncertainty Metric Controls Error in Neural Network-Driven Chemical Discovery',
    authors: 'J. P. Janet, C. Duan, T. Yang, A. Nandy, and H. J. Kulik',
    venue: 'Chemical Science 10, 7913–7922',
    year: 2019,
    url: 'https://doi.org/10.1039/C9SC02298H',
    linkLabel: 'DOI',
    summary: 'Demonstrates calibrated feature-space distance metrics as practical uncertainty estimators in scientific ML.',
  },
  {
    id: 'angelopoulos-2023',
    title: 'Conformal Prediction: A Gentle Introduction',
    authors: 'A. N. Angelopoulos and S. Bates',
    venue: 'Foundations and Trends in Machine Learning 16(4), 494–591',
    year: 2023,
    url: 'https://doi.org/10.1561/2200000101',
    linkLabel: 'DOI',
    summary: 'Accessible tutorial on distribution-free finite-sample prediction intervals and adaptive conformal scores.',
  },
  {
    id: 'gneiting-2007',
    title: 'Strictly Proper Scoring Rules, Prediction, and Estimation',
    authors: 'T. Gneiting and A. E. Raftery',
    venue: 'Journal of the American Statistical Association 102(477), 359–378',
    year: 2007,
    url: 'https://doi.org/10.1198/016214506000001437',
    linkLabel: 'DOI',
    summary: 'Establishes proper scoring rules (NLL, CRPS) for evaluating calibration and sharpness simultaneously.',
  },
];

export function HomeModule({ onOpenModule }: HomeModuleProps) {
  const handleModuleLinkClick = (event: MouseEvent<HTMLAnchorElement>, modId: ActiveModuleId) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) {
      return;
    }
    event.preventDefault();
    onOpenModule(modId);
  };

  return (
    <main className="page-container home-container">
      <section className="home-hero">
        <div className="home-hero-top">
          <p className="eyebrow">Interactive Teaching Lab</p>
          <ThemeToggle />
        </div>
        <h1>Uncertainty Quantification Lab</h1>
        <p className="lead-text">
          Explore how measurement noise and model inadequacy propagate into parameter uncertainty,
          predictive bands, and calibrated confidence intervals.
        </p>
        <p className="home-note">
          An interactive teaching lab built on the same canonical models and information-geometry
          perspective as{' '}
          <a
            href="https://yonatank93.github.io/model-manifold-lab/"
            target="_blank"
            rel="noopener noreferrer"
          >
            <em>Model Manifold Lab</em>
          </a>
          —paired with companion Python notebooks and source code in{' '}
          <a
            href="https://github.com/yonatank93/UQ_tutorial"
            target="_blank"
            rel="noopener noreferrer"
          >
            <code>UQ_tutorial</code>
          </a>
          .
        </p>
      </section>

      <section className="home-modules" aria-label="Available modules">
        <h2>Interactive Modules</h2>

        <div className="module-list">
          {ACTIVE_MODULES.map((mod) => {
            const moduleHref = formatLocationHash(mod.id, 0);
            return (
              <article key={mod.id} className="module-entry">
                <div className="module-entry-head">
                  <span className="module-badge">{mod.badge}</span>
                  <a
                    href={moduleHref}
                    className="primary-btn module-entry-cta"
                    onClick={(event) => handleModuleLinkClick(event, mod.id)}
                  >
                    {mod.ctaLabel}
                  </a>
                </div>
                <h3>
                  <a
                    href={moduleHref}
                    className="module-entry-title-link"
                    onClick={(event) => handleModuleLinkClick(event, mod.id)}
                  >
                    {mod.title}
                  </a>
                </h3>
                <p>{mod.description}</p>
              </article>
            );
          })}

          <div className="module-progress-note" role="status">
            <span className="module-progress-badge">In Progress</span>
            <p>
              <strong>Future modules in progress:</strong> Additional interactive modules covering
              nonparametric surrogates (Gaussian Processes), feature-space distance UQ,
              distribution-free conformal prediction, and calibration diagnostics are currently
              being developed.
            </p>
          </div>
        </div>
      </section>

      <section className="home-references" aria-labelledby="home-references-heading">
        <div className="home-section-head">
          <h2 id="home-references-heading">Foundational Literature &amp; References</h2>
          <p className="home-section-intro">
            The methods and calibration diagnostics explored in these modules draw on classical and
            modern uncertainty quantification literature across physics, statistics, and scientific
            machine learning.
          </p>
        </div>

        <div className="reference-list">
          {UQ_REFERENCES.map((ref) => (
            <article key={ref.id} className="reference-item">
              <h3>
                <a href={ref.url} target="_blank" rel="noopener noreferrer">
                  {ref.title}
                </a>
              </h3>
              <p className="reference-authors">{ref.authors}</p>
              <p className="reference-meta">
                <em>{ref.venue}</em> ({ref.year})
                {' · '}
                <a href={ref.url} target="_blank" rel="noopener noreferrer">
                  {ref.linkLabel}
                </a>
              </p>
              <p className="reference-summary">{ref.summary}</p>
            </article>
          ))}
        </div>
      </section>
    </main>
  );
}
