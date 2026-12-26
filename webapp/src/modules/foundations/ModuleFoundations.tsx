import { useCallback, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { ExplorableModelsSection } from '../../components/common/ExplorableModelsSection';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { SubpageDeck } from '../../components/layout/SubpageDeck';
import type { SubpageDefinition } from '../../components/layout/SubpageDeck';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import type { CostPlotPanZoom } from '../../components/views/CostLandscapePlot';
import { Manifold3DView } from '../../components/views/Manifold3DView';
import type { AxisLabelConfig, ContourCurve3D, SphereSpec3D } from '../../components/views/Manifold3DView';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  computeParamViewSurface,
  computePropagationBase,
  computePropagationContours,
  cost,
  getDefaultParameterBounds,
  getPredictionPresets,
  reparameterizeModel,
  samplePropagationCloud,
  sanitizeParameterBound,
  supportsLogParameterization,
  whiten,
  whitenManifoldMesh,
} from '../../math';
import type { Bounds, ParameterizationMode, PredictionPresetId } from '../../math';
import { getModelById, rationalModel } from '../../models/catalog';
import { useLabStore } from '../../state/useLabStore';
import { SubpageAleatoricEpistemic } from './SubpageAleatoricEpistemic';
import { SubpageModelInadequacy } from './SubpageModelInadequacy';
import { SubpageNoiseAssumptions } from './SubpageNoiseAssumptions';

const DATA_SPACE_AXIS_LABELS: readonly [AxisLabelConfig, AxisLabelConfig, AxisLabelConfig] = [
  { text: 'ỹ₁', mathAxis: { base: 'y', tilde: true, sub: '1' } },
  { text: 'ỹ₂', mathAxis: { base: 'y', tilde: true, sub: '2' } },
  { text: 'ỹ₃', mathAxis: { base: 'y', tilde: true, sub: '3' } },
];

const PRED_SPACE_AXIS_LABELS: readonly [AxisLabelConfig, AxisLabelConfig, AxisLabelConfig] = [
  { text: 'y₁*', mathAxis: { base: 'y', sub: '1', sup: '*' } },
  { text: 'y₂*', mathAxis: { base: 'y', sub: '2', sup: '*' } },
  { text: 'y₃*', mathAxis: { base: 'y', sub: '3', sup: '*' } },
];

const PROJECTED_SAMPLE_COLOR = '#2563eb';

export const MODULE_ONE_SUBPAGES: readonly SubpageDefinition<number>[] = [
  { index: 0, id: 'm1-overview', label: 'Overview' },
  { index: 1, id: 'm1-propagation', label: '1 · Uncertainty Propagation' },
  { index: 2, id: 'm1-aleatoric-epistemic', label: '2 · Aleatoric vs. Epistemic' },
  { index: 3, id: 'm1-inadequacy', label: '3 · Model Inadequacy' },
  { index: 4, id: 'm1-noise-assumptions', label: '4 · Broken Noise Assumptions' },
];

type PropagationStage = 1 | 2 | 3 | 4; // 1=Data, 2=Parameters, 3=Predictions, 4=All Linked
type DisplayMode = 'points' | 'contours' | 'both';

const STAGE_COPY: Readonly<Record<PropagationStage, ReactNode>> = {
  1: (
    <>
      Stage 1 — Data Uncertainty: In whitened coordinates <MathFormula tex="\tilde{\mathbf{y}} = \mathbf{y}/\sigma" />,
      a unit <MathFormula tex="1\sigma" /> sphere and noisy cloud sit around{' '}
      <MathFormula tex="\tilde{\mathbf{y}}" /> and project orthogonally onto{' '}
      <MathFormula tex="\tilde{\mathcal{M}}_{\mathrm{data}}" />.
    </>
  ),
  2: (
    <>
      Stage 2 — Inverse Propagation: Fitting pulls the <MathFormula tex="1\sigma" /> data sphere and
      noisy cluster back into parameter space, warping isotropic noise into an exact{' '}
      <MathFormula tex="1\sigma" /> nonlinear contour and parameter cloud.
    </>
  ),
  3: (
    <>
      Stage 3 — Forward Propagation: Evaluating the model at new query times{' '}
      <MathFormula tex="\mathbf{t}_{\mathrm{pred}}" /> maps parameter uncertainty forward onto the
      prediction manifold <MathFormula tex="\mathcal{M}_{\mathrm{pred}}" />.
    </>
  ),
  4: (
    <>
      All Linked: Trace the <MathFormula tex="1\sigma" /> uncertainty sphere, exact nonlinear{' '}
      <MathFormula tex="1\sigma" /> contour, and sample cloud across Data Space → Parameter Space →
      Prediction Space and the Input–Output curve.
    </>
  ),
};

interface NoiseSliderSpec {
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly decimals: number;
}

function getNoiseSliderSpec(modelId: string): NoiseSliderSpec {
  if (modelId === 'linear') {
    return { min: 0.05, max: 1.0, step: 0.01, decimals: 2 };
  }
  if (modelId === 'two-exponential') {
    return { min: 0.04, max: 0.5, step: 0.01, decimals: 2 };
  }
  return { min: 0.02, max: 0.24, step: 0.005, decimals: 3 };
}

function buildDefaultBoundsMap(modelId: string): Record<ParameterizationMode, readonly [Bounds, Bounds]> {
  const base = getModelById(modelId);
  const rawBounds = getDefaultParameterBounds(base);
  const logBounds = supportsLogParameterization(base)
    ? getDefaultParameterBounds(reparameterizeModel(base, 'log'))
    : rawBounds;
  return { raw: rawBounds, log: logBounds };
}

export interface ModuleFoundationsProps {
  readonly forcedSubpage?: number;
}

export function ModuleFoundations({ forcedSubpage }: ModuleFoundationsProps = {}) {
  const storeSubpage = useLabStore((s) => s.subpages['module-1']);
  const activeSubpage = forcedSubpage ?? storeSubpage;
  const setModuleSubpage = useLabStore((s) => s.setModuleSubpage);

  // Section 1 state (Model, Raw/Log, Editable Bounds, Stage, Display Mode, Prediction t_pred)
  const [modelId, setModelId] = useState('rational');
  const [paramMode, setParamMode] = useState<ParameterizationMode>('raw');
  const [boundsByMode, setBoundsByMode] = useState<Record<ParameterizationMode, readonly [Bounds, Bounds]>>(() =>
    buildDefaultBoundsMap('rational'),
  );
  const [noiseSigma, setNoiseSigma] = useState<number>(rationalModel.defaultSigma[0]!);
  const [nSamples, setNSamples] = useState(50);
  const [showProjectedSamples, setShowProjectedSamples] = useState(true);
  const [seed, setSeed] = useState(17);
  const [stage, setStage] = useState<PropagationStage>(4);
  const [displayMode, setDisplayMode] = useState<DisplayMode>('both');
  const [predPreset, setPredPreset] = useState<Exclude<PredictionPresetId, 'same-as-data'> | 'custom'>('interpolation');
  const [predT, setPredT] = useState<readonly [number, number, number]>(() =>
    getPredictionPresets('rational', rationalModel.defaultObservationPoints).interpolation,
  );

  // Interactive zoom/pan state for Parameter Space & manual 3-D camera reset ticks
  const [paramViewBounds, setParamViewBounds] = useState<readonly [Bounds, Bounds] | null>(null);
  const [dataViewResetTick, setDataViewResetTick] = useState(0);
  const [predViewResetTick, setPredViewResetTick] = useState(0);

  const baseModel = getModelById(modelId);
  const model = useMemo(() => reparameterizeModel(baseModel, paramMode), [baseModel, paramMode]);
  const bounds = boundsByMode[paramMode];
  const noiseSpec = useMemo(() => getNoiseSliderSpec(modelId), [modelId]);
  const obsT: readonly [number, number, number] = [
    model.defaultObservationPoints[0]!,
    model.defaultObservationPoints[1]!,
    model.defaultObservationPoints[2]!,
  ];
  const obsData: readonly [number, number, number] = [
    model.defaultData[0]!,
    model.defaultData[1]!,
    model.defaultData[2]!,
  ];
  const sigma = useMemo<readonly [number, number, number]>(
    () => [noiseSigma, noiseSigma, noiseSigma],
    [noiseSigma],
  );

  const handleSelectModel = (nextId: string) => {
    const nextBase = getModelById(nextId);
    const nextMode: ParameterizationMode =
      paramMode === 'log' && !supportsLogParameterization(nextBase) ? 'raw' : paramMode;
    setModelId(nextId);
    setParamMode(nextMode);
    setBoundsByMode(buildDefaultBoundsMap(nextId));
    setNoiseSigma(nextBase.defaultSigma[0]!);
    setParamViewBounds(null);
    setPredPreset('interpolation');
    setPredT(getPredictionPresets(nextId, nextBase.defaultObservationPoints).interpolation);
  };

  const handleSetParameterization = (nextMode: ParameterizationMode) => {
    setParamMode(nextMode);
    setParamViewBounds(null);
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
    setParamViewBounds(null);
  };

  const handleResetBounds = () => {
    setBoundsByMode((prev) => ({
      ...prev,
      [paramMode]: getDefaultParameterBounds(model),
    }));
    setParamViewBounds(null);
  };

  const handleSelectPredPreset = (preset: Exclude<PredictionPresetId, 'same-as-data'>) => {
    setPredPreset(preset);
    setPredT(getPredictionPresets(modelId, obsT)[preset]);
  };

  const handleSetPredTComponent = (idx: 0 | 1 | 2, val: number) => {
    setPredPreset('custom');
    setPredT((prev) => {
      const copy: [number, number, number] = [prev[0], prev[1], prev[2]];
      copy[idx] = val;
      return copy;
    });
  };

  // Parameter Space zoom & drag pan handlers (preserves view across Noise / Sample changes)
  const clampAxisWindow = useCallback(
    (axis: 0 | 1, lo: number, hi: number): Bounds => {
      const spec = model.parameters[axis]!;
      const domSpan = Math.max(bounds[axis][1] - bounds[axis][0], 1e-4);
      const safeLo = spec.safeMin ?? bounds[axis][0] - domSpan * 2;
      const safeHi = spec.safeMax ?? bounds[axis][1] + domSpan * 2;
      const safeSpan = safeHi - safeLo;
      const minSpan = Math.max(domSpan / 60, 1e-4);
      const maxSpan = Math.min(safeSpan, domSpan * 1.5);
      const span = Math.min(maxSpan, Math.max(minSpan, hi - lo));
      let nextLo = lo;
      let nextHi = lo + span;
      if (nextLo < safeLo) {
        nextLo = safeLo;
        nextHi = safeLo + span;
      }
      if (nextHi > safeHi) {
        nextHi = safeHi;
        nextLo = Math.max(safeLo, safeHi - span);
      }
      return [nextLo, nextHi];
    },
    [model, bounds],
  );

  const handleParamZoomAt = useCallback(
    (factor: number, anchor: readonly [number, number]) => {
      setParamViewBounds((prev) => {
        const cur = prev ?? bounds;
        const curSpan0 = cur[0][1] - cur[0][0];
        const curSpan1 = cur[1][1] - cur[1][0];
        const u0 = (anchor[0] - cur[0][0]) / Math.max(curSpan0, 1e-9);
        const u1 = (anchor[1] - cur[1][0]) / Math.max(curSpan1, 1e-9);
        const nextSpan0 = curSpan0 / factor;
        const nextSpan1 = curSpan1 / factor;
        const next0 = clampAxisWindow(0, anchor[0] - u0 * nextSpan0, anchor[0] + (1 - u0) * nextSpan0);
        const next1 = clampAxisWindow(1, anchor[1] - u1 * nextSpan1, anchor[1] + (1 - u1) * nextSpan1);
        return [next0, next1];
      });
    },
    [bounds, clampAxisWindow],
  );

  const handleParamPanBy = useCallback(
    (dx: number, dy: number) => {
      setParamViewBounds((prev) => {
        const cur = prev ?? bounds;
        const next0 = clampAxisWindow(0, cur[0][0] + dx, cur[0][1] + dx);
        const next1 = clampAxisWindow(1, cur[1][0] + dy, cur[1][1] + dy);
        return [next0, next1];
      });
    },
    [bounds, clampAxisWindow],
  );

  const handleResetParamZoom = useCallback(() => {
    setParamViewBounds(null);
  }, []);

  const paramPanZoom = useMemo<CostPlotPanZoom>(
    () => ({
      enabled: true,
      onZoomAt: handleParamZoomAt,
      onPanBy: handleParamPanBy,
      onReset: handleResetParamZoom,
    }),
    [handleParamZoomAt, handleParamPanBy, handleResetParamZoom],
  );

  // Staged memoization so dragging Noise, Samples K, or zooming Parameter Space never rebuilds 3-D meshes
  const baseGeom = useMemo(
    () => computePropagationBase(model, bounds, obsT, obsData, predT),
    [model, bounds, obsT, obsData, predT],
  );

  const optimumCost = useMemo(
    () => cost(model, baseGeom.optimumTheta, obsT, obsData, sigma),
    [model, baseGeom.optimumTheta, obsT, obsData, sigma],
  );

  const domainParamSurface = useMemo(
    () => computeParamViewSurface(model, bounds, optimumCost, obsT, obsData, sigma, 72),
    [model, bounds, optimumCost, obsT, obsData, sigma],
  );

  const activeParamView = paramViewBounds ?? bounds;
  const zoomedParamSurface = useMemo(
    () =>
      paramViewBounds
        ? computeParamViewSurface(model, paramViewBounds, optimumCost, obsT, obsData, sigma, 72)
        : domainParamSurface,
    [paramViewBounds, domainParamSurface, model, optimumCost, obsT, obsData, sigma],
  );

  const domainCostRange = useMemo<readonly [number, number]>(
    () => [domainParamSurface.costGrid.minCost, domainParamSurface.costGrid.maxCost],
    [domainParamSurface.costGrid.minCost, domainParamSurface.costGrid.maxCost],
  );

  const contourRings = useMemo(
    () =>
      computePropagationContours(
        model,
        domainParamSurface.costGrid,
        optimumCost,
        obsT,
        obsData,
        sigma,
        predT,
        baseGeom.tDense,
        baseGeom.bestFitCurve,
        [1],
        baseGeom.optimumTheta,
      ),
    [
      model,
      domainParamSurface.costGrid,
      optimumCost,
      obsT,
      obsData,
      sigma,
      predT,
      baseGeom.tDense,
      baseGeom.bestFitCurve,
      baseGeom.optimumTheta,
    ],
  );

  const samples = useMemo(
    () =>
      samplePropagationCloud(
        model,
        bounds,
        baseGeom.optimumTheta,
        obsT,
        obsData,
        sigma,
        predT,
        baseGeom.tDense,
        nSamples,
        seed,
      ),
    [model, bounds, baseGeom.optimumTheta, obsT, obsData, sigma, predT, baseGeom.tDense, nSamples, seed],
  );

  const whitenedDataMesh = useMemo(
    () => whitenManifoldMesh(baseGeom.dataMesh, sigma),
    [baseGeom.dataMesh, sigma],
  );
  const whitenedObservedData = useMemo<readonly [number, number, number]>(() => {
    const w = whiten(baseGeom.observedData, sigma);
    return [w[0]!, w[1]!, w[2]!];
  }, [baseGeom.observedData, sigma]);
  const whitenedBestFitData = useMemo<readonly [number, number, number]>(() => {
    const w = whiten(baseGeom.bestFitData, sigma);
    return [w[0]!, w[1]!, w[2]!];
  }, [baseGeom.bestFitData, sigma]);

  const showPoints = displayMode === 'points' || displayMode === 'both';
  const showContours = displayMode === 'contours' || displayMode === 'both';
  const showParams = stage >= 2;
  const showPreds = stage >= 3;

  const dataSpheres = useMemo<readonly SphereSpec3D[]>(
    () =>
      showContours
        ? [{ radius: 1.0, color: '#db2777', opacity: 0.2 }]
        : [],
    [showContours],
  );

  const oneSigmaRing = contourRings[0];

  const dataContourCurves = useMemo<readonly ContourCurve3D[]>(() => {
    if (!showContours || !oneSigmaRing) return [];
    return oneSigmaRing.dataManifoldPolylines.map((poly) => ({
      points: poly,
      color: '#db2777',
      dashed: false,
      width: 2.5,
    }));
  }, [oneSigmaRing, showContours]);

  const predContourCurves = useMemo<readonly ContourCurve3D[]>(() => {
    if (!showContours || !showPreds || !oneSigmaRing) return [];
    return oneSigmaRing.predManifoldPolylines.map((poly) => ({
      points: poly,
      color: '#db2777',
      dashed: false,
      width: 2.5,
    }));
  }, [oneSigmaRing, showContours, showPreds]);

  const paramContourPolylines = useMemo(() => {
    if (!showContours || !showParams || !oneSigmaRing) return [];
    return oneSigmaRing.paramPolylines.map((pts) => ({
      points: pts,
      color: '#db2777',
      width: 2.4,
      dashed: false,
    }));
  }, [oneSigmaRing, showContours, showParams]);

  const ioDomain = useMemo<readonly [number, number]>(
    () => [baseGeom.tDense[0]!, baseGeom.tDense[baseGeom.tDense.length - 1]!],
    [baseGeom.tDense],
  );

  const boundsKey = `${bounds[0][0]},${bounds[0][1]},${bounds[1][0]},${bounds[1][1]}`;
  const dataCameraResetKey = `${modelId}:${paramMode}:${boundsKey}:${dataViewResetTick}`;
  const predCameraResetKey = `${modelId}:${paramMode}:${boundsKey}:${predViewResetTick}`;

  const handleResetModelToDefault = () => {
    handleSelectModel('rational');
    setParamMode('raw');
    setParamViewBounds(null);
  };

  const sharedModelProps = {
    baseModel,
    model,
    paramMode,
    bounds,
    onSelectModel: handleSelectModel,
    onSetParameterization: handleSetParameterization,
    onSetParameterBound: handleSetParameterBound,
    onResetParameterBounds: handleResetBounds,
    onResetModelToDefault: handleResetModelToDefault,
  };

  const predDomainMin = model.inputDomain[0];
  const predDomainMax = model.inputDomain[1];

  return (
    <SubpageDeck
      subpages={MODULE_ONE_SUBPAGES}
      activeSubpage={activeSubpage}
      onSelect={(idx) => setModuleSubpage('module-1', idx)}
    >
      {activeSubpage === 0 ? (
        <section className="subpage-frame overview-frame">
          <div className="overview-hero">
            <p className="eyebrow">Module 1 · Foundations</p>
            <h1>Uncertainty Propagation &amp; Sources of Uncertainty</h1>
            <p className="lead-text">
              Before choosing an uncertainty quantification method, this module builds the geometric
              and statistical foundations across four linked sections:
            </p>
            <ol className="representation-list">
              <li>
                <a
                  href="#foundations/propagation-manifold"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-1', 1);
                  }}
                >
                  Uncertainty Propagation
                </a>
                <span className="representation-desc">
                  {' '}
                  — trace a unit <MathFormula tex="1\sigma" /> sphere and noisy cloud in whitened
                  Data Space (<MathFormula tex="\tilde{\mathbf{y}} = \mathbf{y}/\sigma" />) through
                  Parameter Space (<MathFormula tex="\hat{\boldsymbol{\theta}}" />) into physical
                  Prediction Space (<MathFormula tex="\mathbf{y}^*" /> at{' '}
                  <MathFormula tex="\mathbf{t}_{\mathrm{pred}}" />).
                </span>
              </li>
              <li>
                <a
                  href="#foundations/aleatoric-epistemic"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-1', 2);
                  }}
                >
                  Aleatoric vs. Epistemic Uncertainty
                </a>
                <span className="representation-desc">
                  {' '}
                  — separate reducible uncertainty in the <em>true noiseless curve</em> (
                  <MathFormula tex="\sigma_{\mathrm{epi}} \propto 1/\sqrt{M}" />) from irreducible
                  measurement scatter (<MathFormula tex="\sigma" />) in individual observations{' '}
                  <MathFormula tex="y_{\mathrm{new}}" />.
                </span>
              </li>
              <li>
                <a
                  href="#foundations/model-inadequacy"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-1', 3);
                  }}
                >
                  Model Inadequacy &amp; Structural Bias
                </a>
                <span className="representation-desc">
                  {' '}
                  — add unmodeled physics <MathFormula tex="\delta(t)" /> so{' '}
                  <MathFormula tex="f_{\mathrm{true}} \notin \mathcal{M}" />, see the Large-
                  <MathFormula tex="M" /> Trap via{' '}
                  <MathFormula tex="\delta_\perp^2 + \sigma_{\mathrm{epi}}^2 + \sigma^2" />, and
                  diagnose bias through structured residuals.
                </span>
              </li>
              <li>
                <a
                  href="#foundations/noise-assumptions"
                  className="representation-link"
                  onClick={(e) => {
                    e.preventDefault();
                    setModuleSubpage('module-1', 4);
                  }}
                >
                  Broken Noise Assumptions
                </a>
                <span className="representation-desc">
                  {' '}
                  — keep the model form exact (<MathFormula tex="\delta = 0" />, zero-mean
                  residuals) while diagnosing heteroscedastic <MathFormula tex="\sigma(t)" /> and
                  heavy-tailed outliers where constant-<MathFormula tex="\hat{\sigma}" /> Gaussian
                  intervals fail.
                </span>
              </li>
            </ol>

            <ExplorableModelsSection
              description={
                <>
                  Switch among Linear, Rational, and Sum of Two Exponentials throughout Sections
                  1–4; in Section 1, also toggle Raw (<MathFormula tex="\theta" />) vs. Log (
                  <MathFormula tex="\ln\theta" />) coordinates and edit parameter bounds live.
                </>
              }
            />

            <div className="overview-cta-row">
              <button
                type="button"
                className="primary-btn"
                onClick={() => setModuleSubpage('module-1', 1)}
              >
                Begin Section 1: Uncertainty Propagation →
              </button>
              <span className="nav-hint">
                Or click any section above, or use the right-edge rail / ↑ ↓ keys to navigate.
              </span>
            </div>
          </div>
        </section>
      ) : activeSubpage === 1 ? (
        <section className="subpage-frame">
          <div className="interactive-shell">
            <div className="interactive-main">
              {/* Top row: Narrative + Staged Propagation Controls (left) & Medium Input–Output (right) */}
              <div className="m1-top-row">
                <div className="m1-narrative-card">
                  <h2>1 · Uncertainty Propagation: Data → Parameters → Predictions</h2>

                  <div className="m1-controls-bar">
                    <div className="chip-group" role="group" aria-label="Propagation stages">
                      {(
                        [
                          [1, '1. Data'],
                          [2, '2. Parameters'],
                          [3, '3. Predictions'],
                          [4, 'All Linked'],
                        ] as const
                      ).map(([st, label]) => (
                        <button
                          key={st}
                          type="button"
                          className={stage === st ? 'chip-btn is-accent' : 'chip-btn'}
                          onClick={() => setStage(st)}
                        >
                          {label}
                        </button>
                      ))}
                      <button
                        type="button"
                        className="chip-btn"
                        onClick={() => setStage((s) => (s === 4 ? 1 : ((s + 1) as PropagationStage)))}
                        title="Advance to next propagation stage"
                      >
                        Step →
                      </button>
                    </div>

                    <div className="chip-group" role="group" aria-label="Uncertainty representation">
                      <button
                        type="button"
                        className={displayMode === 'points' ? 'chip-btn is-accent' : 'chip-btn'}
                        onClick={() => setDisplayMode('points')}
                      >
                        Points
                      </button>
                      <button
                        type="button"
                        className={displayMode === 'contours' ? 'chip-btn is-accent' : 'chip-btn'}
                        onClick={() => setDisplayMode('contours')}
                      >
                        <MathFormula tex="1\sigma" /> Sphere &amp; Contour
                      </button>
                      <button
                        type="button"
                        className={displayMode === 'both' ? 'chip-btn is-accent' : 'chip-btn'}
                        onClick={() => setDisplayMode('both')}
                      >
                        Both
                      </button>
                    </div>
                  </div>

                  <div className="m1-step-body">
                    <p className="ws-subtitle">{STAGE_COPY[stage]}</p>
                  </div>

                  <div className="metrics-strip">
                    <div className="metric-box">
                      <span className="metric-label">
                        Best Fit <MathFormula tex="\hat{\boldsymbol{\theta}}" />
                      </span>
                      <span className="metric-value">
                        ({baseGeom.optimumTheta[0].toFixed(2)}, {baseGeom.optimumTheta[1].toFixed(2)})
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">
                        Min Loss <MathFormula tex="L(\hat{\boldsymbol{\theta}})" />
                      </span>
                      <span className="metric-value">{optimumCost.toFixed(3)}</span>
                    </div>
                    <div className="metric-box is-accent">
                      <span className="metric-label">
                        Query <MathFormula tex="\mathbf{t}_{\mathrm{pred}}" />
                      </span>
                      <span className="metric-value">
                        ({predT[0].toFixed(1)}, {predT[1].toFixed(1)}, {predT[2].toFixed(1)})
                      </span>
                    </div>
                  </div>
                </div>

                {/* Medium Input–Output overview tying t_data (orange) and t_pred (indigo) to the curve */}
                <figure className="viz-card">
                  <div className="viz-card-head">
                    <span className="viz-caption">
                      Input–Output View: <MathFormula tex="\mathbf{t}_{\mathrm{data}}" /> vs.{' '}
                      <MathFormula tex="\mathbf{t}_{\mathrm{pred}}" />
                    </span>
                  </div>
                  <p className="viz-card-desc">
                    Observed data at <MathFormula tex="\mathbf{t}_{\mathrm{data}}" /> (orange)
                    constrain <MathFormula tex="\hat{\boldsymbol{\theta}}" /> and map{' '}
                    <MathFormula tex="1\sigma" /> uncertainty onto{' '}
                    <MathFormula tex="\mathbf{t}_{\mathrm{pred}}" /> (indigo).
                  </p>
                  <div className="viz-plot-host">
                    <PredictionBandPlot
                      xDomain={ioDomain}
                      height={260}
                      bands={
                        showContours && showPreds && oneSigmaRing
                          ? [
                              {
                                t: baseGeom.tDense,
                                lower: oneSigmaRing.ioLower,
                                upper: oneSigmaRing.ioUpper,
                                color: '#db2777',
                                opacity: 0.24,
                              },
                            ]
                          : []
                      }
                      curves={[
                        ...(showPoints && showPreds
                          ? samples.map((s) => ({
                              t: baseGeom.tDense,
                              y: s.curve,
                              color: s.color,
                              width: 0.85,
                              opacity: 0.18,
                            }))
                          : []),
                        { t: baseGeom.tDense, y: baseGeom.bestFitCurve, color: '#0f766e', width: 2.3 },
                      ]}
                      points={[
                        { t: obsT, y: obsData, sigma, color: '#c2410c', radius: 4.1 },
                        { t: predT, y: baseGeom.predBestFit, color: '#4f46e5', radius: 4.3 },
                      ]}
                    />
                  </div>
                  <div className="viz-legend">
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#c2410c' }} />
                      Data <MathFormula tex="\mathbf{t}_{\mathrm{data}}" /> (<MathFormula tex="\pm\sigma" />)
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#4f46e5' }} />
                      Query <MathFormula tex="\mathbf{t}_{\mathrm{pred}}" />
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-band" style={{ background: '#db2777' }} />
                      <MathFormula tex="1\sigma" /> band &amp; samples
                    </span>
                  </div>
                </figure>
              </div>

              {/* Bottom row: 3 linked panels flowing Data Space -> Parameter Space -> Prediction Space */}
              <div className="ws-grid-3 m1-bottom-row">
                {/* Panel 1: Data Space (3-D at t_data) */}
                <figure
                  className={
                    stage === 1 ? 'viz-card m1-panel-active' : 'viz-card'
                  }
                >
                  <div className="viz-card-head">
                    <span className="viz-caption">
                      1. Data Space <MathFormula tex="\tilde{\mathbf{y}} = \mathbf{y}/\sigma" /> (at{' '}
                      <MathFormula tex="\mathbf{t}_{\mathrm{data}}" />)
                    </span>
                    <button
                      type="button"
                      className="chip-btn"
                      style={{ padding: '0.1rem 0.42rem', fontSize: '0.68rem' }}
                      onClick={() => setDataViewResetTick((n) => n + 1)}
                      title="Reset 3-D camera and axis framing to current noise σ"
                    >
                      Reset view
                    </button>
                  </div>
                  <Manifold3DView
                    mesh={whitenedDataMesh}
                    surfaceColor="#0f766e"
                    manifoldAnchor={whitenedBestFitData}
                    offManifoldAnchor={whitenedObservedData}
                    spheres={dataSpheres}
                    contourCurves={dataContourCurves}
                    axisLabels={DATA_SPACE_AXIS_LABELS}
                    cameraResetKey={dataCameraResetKey}
                    lockFrameToResetKey
                    coloredPoints={
                      showPoints
                        ? samples.map((s) => ({
                            point: s.dataPoint,
                            connectorTo: showProjectedSamples ? s.dataProj : undefined,
                            color: s.color,
                            connectorColor: PROJECTED_SAMPLE_COLOR,
                          }))
                        : []
                    }
                    secondaryPoints={
                      showPoints && showProjectedSamples
                        ? samples.map((s) => ({
                            point: s.dataProj,
                            color: PROJECTED_SAMPLE_COLOR,
                          }))
                        : []
                    }
                    showConnectors={showProjectedSamples}
                  />
                  <div className="viz-legend">
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#0f766e' }} />
                      <MathFormula tex="\tilde{\mathcal{M}}_{\mathrm{data}}" />
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#c2410c' }} />
                      <MathFormula tex="\tilde{\mathbf{y}}" />
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#be185d' }} />
                      <MathFormula tex="1\sigma" /> &amp; samples
                    </span>
                    {showPoints && showProjectedSamples ? (
                      <span className="viz-legend-item">
                        <span className="swatch-dot" style={{ background: PROJECTED_SAMPLE_COLOR }} />
                        Projected
                      </span>
                    ) : null}
                  </div>
                </figure>

                {/* Panel 2: Parameter Space (2-D with scroll-zoom & drag-pan) */}
                <figure
                  className={
                    stage === 2
                      ? 'viz-card m1-panel-active'
                      : !showParams
                        ? 'viz-card m1-panel-dimmed'
                        : 'viz-card'
                  }
                >
                  <div className="viz-card-head">
                    <span className="viz-caption">
                      2. Parameter Space <MathFormula tex="\mathbb{R}^2" /> (Inverse UQ)
                    </span>
                    {paramViewBounds ? (
                      <button
                        type="button"
                        className="chip-btn is-accent"
                        style={{ padding: '0.1rem 0.42rem', fontSize: '0.68rem' }}
                        onClick={handleResetParamZoom}
                        title="Reset parameter space zoom and pan (or double-click plot)"
                      >
                        Reset zoom
                      </button>
                    ) : null}
                  </div>
                  <div className="viz-plot-host">
                    <CostLandscapePlot
                      costGrid={zoomedParamSurface.costGrid}
                      contours={zoomedParamSurface.bgContours}
                      bounds={activeParamView}
                      costRange={domainCostRange}
                      xLabel={model.parameters[0]?.symbol}
                      yLabel={model.parameters[1]?.symbol}
                      optimum={baseGeom.optimumTheta}
                      showFold={Boolean(model.exchangeSymmetric)}
                      polylines={paramContourPolylines}
                      panZoom={paramPanZoom}
                      coloredPoints={
                        showPoints && showParams
                          ? samples.map((s) => ({ pt: s.paramPoint, color: s.color }))
                          : []
                      }
                    />
                  </div>
                  <div className="viz-legend">
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#f59e0b' }} />
                      MLE <MathFormula tex="\hat{\boldsymbol{\theta}}" />
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-line" style={{ background: '#db2777' }} />
                      <MathFormula tex="1\sigma" /> contour &amp; samples
                    </span>
                  </div>
                </figure>

                {/* Panel 3: Prediction Space (3-D at t_pred) */}
                <figure
                  className={
                    stage === 3
                      ? 'viz-card m1-panel-active'
                      : !showPreds
                        ? 'viz-card m1-panel-dimmed'
                        : 'viz-card'
                  }
                >
                  <div className="viz-card-head">
                    <span className="viz-caption">
                      3. Prediction Space <MathFormula tex="\mathbf{y}^*" /> (at{' '}
                      <MathFormula tex="\mathbf{t}_{\mathrm{pred}}" />)
                    </span>
                    <button
                      type="button"
                      className="chip-btn"
                      style={{ padding: '0.1rem 0.42rem', fontSize: '0.68rem' }}
                      onClick={() => setPredViewResetTick((n) => n + 1)}
                      title="Reset 3-D camera view"
                    >
                      Reset view
                    </button>
                  </div>
                  <Manifold3DView
                    mesh={baseGeom.predMesh}
                    surfaceColor="#4f46e5"
                    manifoldAnchor={baseGeom.predBestFit}
                    offManifoldAnchor={null}
                    contourCurves={predContourCurves}
                    axisLabels={PRED_SPACE_AXIS_LABELS}
                    cameraResetKey={predCameraResetKey}
                    coloredPoints={
                      showPoints && showPreds
                        ? samples.map((s) => ({
                            point: s.predPoint,
                            color: s.color,
                          }))
                        : []
                    }
                    showConnectors={false}
                    dimNonEssential={!showPreds}
                  />
                  <div className="viz-legend">
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#4f46e5' }} />
                      <MathFormula tex="\mathcal{M}_{\mathrm{pred}}" />
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-line" style={{ background: '#db2777' }} />
                      <MathFormula tex="1\sigma" /> contour &amp; samples
                    </span>
                  </div>
                </figure>
              </div>
            </div>

            {/* Right Sidebar: Model & Bounds + Data Uncertainty + Prediction Space Controls */}
            <aside className="interactive-sidebar">
              <ModelSelectorSidebar
                model={model}
                parameterization={paramMode}
                parameterBounds={bounds}
                onSelectModel={handleSelectModel}
                onSetParameterization={handleSetParameterization}
                onSetParameterBound={handleSetParameterBound}
                onResetParameterBounds={handleResetBounds}
                onReset={() => {
                  handleSelectModel('rational');
                  setParamMode('raw');
                  setNoiseSigma(rationalModel.defaultSigma[0]!);
                  setNSamples(50);
                  setShowProjectedSamples(true);
                  setStage(4);
                  setDisplayMode('both');
                  setParamViewBounds(null);
                  setDataViewResetTick((n) => n + 1);
                  setPredViewResetTick((n) => n + 1);
                }}
              />

              <div className="sidebar-card">
                <div className="sidebar-card-title">
                  <span>
                    Data Uncertainty (<MathFormula tex="\mathbf{t}_{\mathrm{data}}" />)
                  </span>
                  <button type="button" className="chip-btn" onClick={() => setSeed((s) => s + 1)}>
                    Resample
                  </button>
                </div>
                <label className="slider-row">
                  <span>
                    Noise <MathFormula tex="\sigma" />
                  </span>
                  <input
                    type="range"
                    min={noiseSpec.min}
                    max={noiseSpec.max}
                    step={noiseSpec.step}
                    value={noiseSigma}
                    onChange={(e) => setNoiseSigma(Number(e.target.value))}
                  />
                  <span className="slider-val">{noiseSigma.toFixed(noiseSpec.decimals)}</span>
                </label>
                <label className="slider-row">
                  <span>
                    Samples <MathFormula tex="K" />
                  </span>
                  <input
                    type="range"
                    min={10}
                    max={100}
                    step={5}
                    value={nSamples}
                    onChange={(e) => setNSamples(Number(e.target.value))}
                  />
                  <span className="slider-val">{nSamples}</span>
                </label>
                <label
                  className="toggle-row"
                  style={{ paddingTop: '0.2rem', borderTop: '1px solid var(--border)' }}
                >
                  <span>
                    Project samples onto <MathFormula tex="\tilde{\mathcal{M}}_{\mathrm{data}}" />
                  </span>
                  <input
                    type="checkbox"
                    checked={showProjectedSamples}
                    onChange={(e) => setShowProjectedSamples(e.target.checked)}
                  />
                </label>
              </div>

              <div className="sidebar-card">
                <div className="sidebar-card-title">
                  <span>
                    Prediction Space (<MathFormula tex="\mathbf{t}_{\mathrm{pred}}" />)
                  </span>
                </div>
                <div className="chip-group">
                  {(
                    [
                      ['interpolation', 'Interpolation'],
                      ['extrapolation', 'Extrapolation'],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      className={predPreset === id ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => handleSelectPredPreset(id)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                {([0, 1, 2] as const).map((idx) => (
                  <label key={idx} className="slider-row">
                    <span>
                      <MathFormula tex={`t_${idx + 1}^*`} />
                    </span>
                    <input
                      type="range"
                      min={predDomainMin}
                      max={predDomainMax}
                      step={0.05}
                      value={predT[idx]}
                      onChange={(e) => handleSetPredTComponent(idx, Number(e.target.value))}
                    />
                    <span className="slider-val">{predT[idx].toFixed(2)}</span>
                  </label>
                ))}
              </div>
            </aside>
          </div>
        </section>
      ) : activeSubpage === 2 ? (
        <SubpageAleatoricEpistemic {...sharedModelProps} />
      ) : activeSubpage === 3 ? (
        <SubpageModelInadequacy {...sharedModelProps} />
      ) : (
        <SubpageNoiseAssumptions {...sharedModelProps} />
      )}
    </SubpageDeck>
  );
}
