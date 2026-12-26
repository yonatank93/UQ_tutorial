import { useMemo, useState } from 'react';
import { ExplorableModelsSection } from '../../components/common/ExplorableModelsSection';
import { MathFormula } from '../../components/common/MathFormula';
import { SubpageDeck } from '../../components/layout/SubpageDeck';
import type { SubpageDefinition } from '../../components/layout/SubpageDeck';
import {
  getDefaultParameterBounds,
  reparameterizeModel,
  sanitizeParameterBound,
  supportsLogParameterization,
} from '../../math';
import type { Bounds, ParameterizationMode } from '../../math';
import { getModelById } from '../../models/catalog';
import { useLabStore } from '../../state/useLabStore';
import { SubpageBootstrapEnsembles } from './SubpageBootstrapEnsembles';
import { SubpageBootstrapStress } from './SubpageBootstrapStress';
import { SubpageComparison } from './SubpageComparison';
import { SubpageDeltaMethod } from './SubpageDeltaMethod';
import { SubpageFimCurvature } from './SubpageFimCurvature';
import { SubpageLaplaceApprox } from './SubpageLaplaceApprox';
import { SubpageMcmcEnsemble } from './SubpageMcmcEnsemble';
import { SubpageMcmcHmc } from './SubpageMcmcHmc';
import { SubpageMcmcMh } from './SubpageMcmcMh';
import { SubpageMcmcTempering } from './SubpageMcmcTempering';
import { SubpageParamProfile } from './SubpageParamProfile';
import { SubpagePredProfile } from './SubpagePredProfile';

function buildDefaultBoundsMap(
  modelId: string,
): Record<ParameterizationMode, readonly [Bounds, Bounds]> {
  const base = getModelById(modelId);
  const rawBounds = getDefaultParameterBounds(base);
  const logBounds = supportsLogParameterization(base)
    ? getDefaultParameterBounds(reparameterizeModel(base, 'log'))
    : rawBounds;
  return { raw: rawBounds, log: logBounds };
}

export const MODULE_TWO_SUBPAGES: readonly SubpageDefinition<number>[] = [
  { index: 0, id: 'm2-overview', label: 'Overview', badge: 'i' },
  {
    index: 1,
    id: 'm2-fim',
    label: '1A · Fisher Information & Curvature',
    badge: '1A',
    part: 'Part 1 · Local Analytical UQ',
  },
  {
    index: 2,
    id: 'm2-delta',
    label: '1B · Delta Method (Forward Propagation)',
    badge: '1B',
    part: 'Part 1 · Local Analytical UQ',
  },
  {
    index: 3,
    id: 'm2-laplace',
    label: '1C · Laplace Approximation (Priors & MAP)',
    badge: '1C',
    part: 'Part 1 · Local Analytical UQ',
  },
  {
    index: 4,
    id: 'm2-param-profile',
    label: '2A · Parameter Profile & Identifiability',
    badge: '2A',
    part: 'Part 2 · Profile Likelihood',
  },
  {
    index: 5,
    id: 'm2-pred-profile',
    label: '2B · Prediction Profile Likelihood',
    badge: '2B',
    part: 'Part 2 · Profile Likelihood',
  },
  {
    index: 6,
    id: 'm2-boot-ensembles',
    label: '3A · Bootstrap Ensembles',
    badge: '3A',
    part: 'Part 3 · Bootstrapping & Resampling',
  },
  {
    index: 7,
    id: 'm2-boot-stress',
    label: '3B · Stress-Testing Assumptions',
    badge: '3B',
    part: 'Part 3 · Bootstrapping & Resampling',
  },
  {
    index: 8,
    id: 'm2-mcmc-mh',
    label: '4A · Metropolis–Hastings & Diagnostics',
    badge: '4A',
    part: 'Part 4 · Bayesian Sampling',
  },
  {
    index: 9,
    id: 'm2-mcmc-ensemble',
    label: '4B · Affine-Invariant Ensemble Sampling',
    badge: '4B',
    part: 'Part 4 · Bayesian Sampling',
  },
  {
    index: 10,
    id: 'm2-mcmc-hmc',
    label: '4C · Hamiltonian Monte Carlo (HMC)',
    badge: '4C',
    part: 'Part 4 · Bayesian Sampling',
  },
  {
    index: 11,
    id: 'm2-mcmc-tempering',
    label: '4D · Parallel Tempering & Inadequacy (T*)',
    badge: '4D',
    part: 'Part 4 · Bayesian Sampling',
  },
  {
    index: 12,
    id: 'm2-comparison',
    label: '5 · Head-to-Head Parametric Comparison',
    badge: '5',
    part: 'Part 5 · Synthesis & Comparison',
  },
];

export function ModuleParametric() {
  const activeSubpage = useLabStore((s) => s.subpages['module-2']);
  const setModuleSubpage = useLabStore((s) => s.setModuleSubpage);

  const [modelId, setModelId] = useState('rational');
  const [paramMode, setParamMode] = useState<ParameterizationMode>('raw');
  const [boundsByMode, setBoundsByMode] = useState<
    Record<ParameterizationMode, readonly [Bounds, Bounds]>
  >(() => buildDefaultBoundsMap('rational'));
  const [sigmaScale, setSigmaScale] = useState(1.0);
  const [confidence, setConfidence] = useState(0.95);

  const baseModel = getModelById(modelId);
  const model = useMemo(() => reparameterizeModel(baseModel, paramMode), [baseModel, paramMode]);
  const bounds = boundsByMode[paramMode];

  const handleSelectModel = (id: string) => {
    const nextBase = getModelById(id);
    setModelId(id);
    setBoundsByMode(buildDefaultBoundsMap(id));
    if (!supportsLogParameterization(nextBase)) {
      setParamMode('raw');
    }
  };

  const handleSetParameterization = (mode: ParameterizationMode) => {
    if (mode === 'log' && !supportsLogParameterization(baseModel)) return;
    setParamMode(mode);
  };

  const handleSetParameterBound = (axis: 0 | 1, end: 'min' | 'max', value: number) => {
    const spec = model.parameters[axis]!;
    setBoundsByMode((prev) => {
      const cur = prev[paramMode];
      const nextAxis = sanitizeParameterBound(
        spec,
        end === 'min' ? value : cur[axis][0],
        end === 'max' ? value : cur[axis][1],
        end,
      );
      const nextPair: readonly [Bounds, Bounds] =
        axis === 0 ? [nextAxis, cur[1]] : [cur[0], nextAxis];
      return { ...prev, [paramMode]: nextPair };
    });
  };

  const handleResetParameterBounds = () => {
    setBoundsByMode((prev) => ({
      ...prev,
      [paramMode]: getDefaultParameterBounds(model),
    }));
  };

  const handleResetAll = () => {
    setModelId('rational');
    setParamMode('raw');
    setBoundsByMode(buildDefaultBoundsMap('rational'));
    setSigmaScale(1.0);
    setConfidence(0.95);
  };

  const sharedProps = {
    baseModel,
    model,
    paramMode,
    bounds,
    sigmaScale,
    confidence,
    onSelectModel: handleSelectModel,
    onSetParameterization: handleSetParameterization,
    onSetParameterBound: handleSetParameterBound,
    onResetParameterBounds: handleResetParameterBounds,
    onSetSigmaScale: setSigmaScale,
    onSetConfidence: setConfidence,
    onResetAll: handleResetAll,
  };

  return (
    <SubpageDeck
      subpages={MODULE_TWO_SUBPAGES}
      activeSubpage={activeSubpage}
      onSelect={(idx) => setModuleSubpage('module-2', idx)}
    >
      {activeSubpage === 0 ? (
        <section className="subpage-frame overview-frame">
          <div className="overview-hero">
            <p className="eyebrow">Module 2 · Parametric Uncertainty Quantification</p>
            <h1>Parametric Uncertainty Quantification</h1>
            <p className="lead-text">
              Given a mechanistic model <MathFormula tex="f(t;\boldsymbol{\theta})" />, climb a
              five-part ladder that progressively relaxes modeling assumptions—tracing both
              parameter uncertainty and forward prediction bounds on the same canonical models:
            </p>

            <ol className="representation-list">
              <li>
                <strong>Part 1 · Local Analytical UQ:</strong>{' '}
                <a
                  href="#parametric/fim-curvature"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 1);
                  }}
                >
                  1A · FIM &amp; Local Curvature
                </a>
                ,{' '}
                <a
                  href="#parametric/delta-method"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 2);
                  }}
                >
                  1B · Delta Method
                </a>
                , and{' '}
                <a
                  href="#parametric/laplace-approximation"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 3);
                  }}
                >
                  1C · Laplace Approximation
                </a>
                <span className="representation-desc">
                  {' '}
                  — estimate parameter covariance locally via the FIM (
                  <MathFormula tex="\mathcal{I}^{-1}" /> in 1A), push it forward into prediction
                  bands by linearizing <MathFormula tex="f" /> (Delta Method in 1B), and add a
                  Gaussian prior curvature <MathFormula tex="\sigma_0^{-2}I" /> to get a local
                  Bayesian posterior (Laplace in 1C).
                </span>
              </li>
              <li>
                <strong>Part 2 · Profile Likelihood &amp; Identifiability:</strong>{' '}
                <a
                  href="#parametric/parameter-profile"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 4);
                  }}
                >
                  2A · Parameter Profile &amp; Identifiability
                </a>{' '}
                and{' '}
                <a
                  href="#parametric/prediction-profile"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 5);
                  }}
                >
                  2B · Prediction Profile Likelihood
                </a>
                <span className="representation-desc">
                  {' '}
                  — drop local quadraticity by sweeping exact nonlinear loss valleys to diagnose
                  identifiability and compute exact asymmetric parameter and prediction CIs.
                </span>
              </li>
              <li>
                <strong>Part 3 · Bootstrapping &amp; Resampling:</strong>{' '}
                <a
                  href="#parametric/bootstrap-ensembles"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 6);
                  }}
                >
                  3A · Bootstrap Ensembles
                </a>{' '}
                and{' '}
                <a
                  href="#parametric/bootstrap-stress-testing"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 7);
                  }}
                >
                  3B · Stress-Testing Assumptions
                </a>
                <span className="representation-desc">
                  {' '}
                  — estimate sampling distributions empirically via Parametric, Residual, and Pairs
                  resampling, then test robustness under model inadequacy, heteroscedasticity,
                  heavy tails, and correlated noise.
                </span>
              </li>
              <li>
                <strong>Part 4 · Bayesian Sampling:</strong>{' '}
                <a
                  href="#parametric/mcmc-mh"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 8);
                  }}
                >
                  4A · Metropolis–Hastings
                </a>
                ,{' '}
                <a
                  href="#parametric/mcmc-ensemble"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 9);
                  }}
                >
                  4B · Affine-Invariant Ensemble
                </a>
                ,{' '}
                <a
                  href="#parametric/mcmc-hmc"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 10);
                  }}
                >
                  4C · Hamiltonian Monte Carlo
                </a>
                , and{' '}
                <a
                  href="#parametric/mcmc-tempering"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 11);
                  }}
                >
                  4D · Parallel Tempering &amp; Inadequacy (T*)
                </a>
                <span className="representation-desc">
                  {' '}
                  — sample exact non-Gaussian posteriors with animated proposals, stretch rays,
                  symplectic leapfrog arcs, and replica-exchange tempering across twin modes and
                  misspecified models.
                </span>
              </li>
              <li>
                <strong>Part 5 · Synthesis &amp; Comparison:</strong>{' '}
                <a
                  href="#parametric/comparison"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-2', 12);
                  }}
                >
                  5 · Head-to-Head Parametric Comparison
                </a>
                <span className="representation-desc">
                  {' '}
                  — superimpose FIM/Delta, Laplace, Profile Likelihood, Bootstrap, and MCMC/PT on
                  the exact same loss landscape and prediction space to compare assumptions,
                  intervals, and failure modes directly.
                </span>
              </li>
            </ol>

            <ExplorableModelsSection
              description={
                <>
                  Verify exact agreement on <strong>Linear</strong>, watch local ellipses diverge
                  along the curved <strong>Rational</strong> valley, and inspect stiff/sloppy folds
                  on <strong>Sum of Two Exponentials</strong> in both Raw (
                  <MathFormula tex="\theta" />) and Log (<MathFormula tex="\ln\theta" />) scales.
                </>
              }
            />

            <div className="overview-cta-row">
              <button
                type="button"
                className="primary-btn"
                onClick={() => setModuleSubpage('module-2', 1)}
              >
                Begin Part 1A: FIM &amp; Local Curvature →
              </button>
              <span className="nav-hint">
                Or click any section above, or use the right-edge rail / ↑ ↓ keys to navigate.
              </span>
            </div>
          </div>
        </section>
      ) : activeSubpage === 1 ? (
        <SubpageFimCurvature {...sharedProps} />
      ) : activeSubpage === 2 ? (
        <SubpageDeltaMethod {...sharedProps} />
      ) : activeSubpage === 3 ? (
        <SubpageLaplaceApprox {...sharedProps} />
      ) : activeSubpage === 4 ? (
        <SubpageParamProfile {...sharedProps} />
      ) : activeSubpage === 5 ? (
        <SubpagePredProfile {...sharedProps} />
      ) : activeSubpage === 6 ? (
        <SubpageBootstrapEnsembles {...sharedProps} />
      ) : activeSubpage === 7 ? (
        <SubpageBootstrapStress {...sharedProps} />
      ) : activeSubpage === 8 ? (
        <SubpageMcmcMh {...sharedProps} />
      ) : activeSubpage === 9 ? (
        <SubpageMcmcEnsemble {...sharedProps} />
      ) : activeSubpage === 10 ? (
        <SubpageMcmcHmc {...sharedProps} />
      ) : activeSubpage === 11 ? (
        <SubpageMcmcTempering {...sharedProps} />
      ) : (
        <SubpageComparison {...sharedProps} />
      )}
    </SubpageDeck>
  );
}
