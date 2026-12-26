import { useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { BootstrapReplicatePlot } from '../../components/views/BootstrapReplicatePlot';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import type {
  MarginalHistogramConfig,
  PolylineLayer,
  ScatterLayer,
} from '../../components/views/CostLandscapePlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  computeDeltaMethodBand,
  computeFimAnalysis,
  computeFimEllipse,
  createBootstrapStream,
  extractContours,
  fimDeltaCostThreshold,
  findBestFit,
  makeBootstrapDataset,
  predict,
  sampleCostGrid,
} from '../../math';
import type { BootstrapKind, BootstrapStream } from '../../math';
import { SidebarLockBadge } from './PriorControls';
import type { ParametricSharedProps } from './SubpageFimCurvature';

const INITIAL_BOOTSTRAP_REPS = 50;
const DRAW_INTERVAL_MS = 105;

type BootStep = 1 | 2 | 3 | 4;

const STEP_META: Readonly<
  Record<BootStep, { readonly tex: string; readonly copy: ReactNode }>
> = {
  1: {
    tex: '\\mathcal{D} \\;\\xrightarrow{\\text{generate } B \\text{ synthetic datasets}}\\mathcal{D}^{(b)} \\;\\xrightarrow{\\text{refit}}\\hat{\\boldsymbol{\\theta}}^{(b)} \\;\\longmapsto\\; f(t;\\hat{\\boldsymbol{\\theta}}^{(b)})',
    copy: (
      <>
        <strong>Goal:</strong> Part 1 assumed a local Gaussian bowl; Part 2 trusted an exact
        likelihood <MathFormula tex="L(\boldsymbol{\theta})" />. <strong>Bootstrapping</strong>{' '}
        skips both: generate <MathFormula tex="B" /> synthetic training datasets{' '}
        <MathFormula tex="\mathcal{D}^{(b)}" /> from the original data (<MathFormula tex="M=24" />{' '}
        points), refit each one, and measure the empirical spread. Steps 2–4 show three ways to
        build <MathFormula tex="\mathcal{D}^{(b)}" />.
      </>
    ),
  },
  2: {
    tex: 'y_m^{(b)} = \\hat{y}_m + \\epsilon_m^{(b)}, \\qquad \\hat{y}_m = f(t_m;\\hat{\\boldsymbol{\\theta}}), \\qquad \\epsilon_m^{(b)} \\sim \\mathcal{N}(0, \\sigma_m^2)',
    copy: (
      <>
        <strong>How <MathFormula tex="\mathcal{D}^{(b)}" /> is built:</strong> Fit{' '}
        <MathFormula tex="\mathcal{D}" /> once to get the curve <MathFormula tex="\hat{y}_m" />,
        then add fresh Gaussian noise <strong>around <MathFormula tex="\hat{y}_m" /></strong> (not
        around noisy <MathFormula tex="y_m" />, which would double-count noise). Captures curved
        valleys, but trusts the model form and nominal Gaussian <MathFormula tex="\sigma" />.
      </>
    ),
  },
  3: {
    tex: 'y_m^{(b)} = \\hat{y}_m + e^*_{k_m}, \\qquad e^*_i = \\sqrt{\\tfrac{M}{M-P}}\\,\\big(y_i - \\hat{y}_i - \\bar{e}\\big)',
    copy: (
      <>
        <strong>How <MathFormula tex="\mathcal{D}^{(b)}" /> is built:</strong> Fit{' '}
        <MathFormula tex="\mathcal{D}" /> once to get <MathFormula tex="\hat{y}_m" /> and observed
        residuals <MathFormula tex="e^*_i" />, then resample those residuals with replacement onto{' '}
        <MathFormula tex="\hat{y}_m" /> at fixed <MathFormula tex="t_m" />. Drops Gaussianity, but
        still assumes uniform noise across <MathFormula tex="t" />.
      </>
    ),
  },
  4: {
    tex: '\\mathcal{D}^{(b)} = \\big\\{(t_{k_m}, y_{k_m})\\big\\}_{m=1}^M \\quad \\text{(drawn with replacement from } \\mathcal{D}\\text{)}',
    copy: (
      <>
        <strong>How <MathFormula tex="\mathcal{D}^{(b)}" /> is built:</strong> No initial fit
        needed—sample <MathFormula tex="M" /> original <MathFormula tex="(t_m, y_m)" /> points
        directly with replacement (top-right: gray = skipped <MathFormula tex="0\times" />, larger
        indigo = <MathFormula tex="2\times" />–<MathFormula tex="3\times" />). Handles varying
        variance and outliers!
      </>
    ),
  },
};

const KIND_LABELS: Readonly<Record<BootstrapKind, string>> = {
  parametric: 'Parametric',
  residual: 'Residual',
  pairs: 'Pairs (Case)',
};

export function SubpageBootstrapEnsembles({
  baseModel,
  model,
  paramMode,
  bounds,
  sigmaScale,
  confidence,
  onSelectModel,
  onSetParameterization,
  onSetParameterBound,
  onResetParameterBounds,
  onSetSigmaScale,
  onSetConfidence,
  onResetAll,
}: ParametricSharedProps) {
  const [step, setStep] = useState<BootStep>(1);
  const [kind, setKind] = useState<BootstrapKind>('pairs');
  const [seed, setSeed] = useState(17);
  const [isPlaying, setIsPlaying] = useState(false);
  const [streamVersion, setStreamVersion] = useState(0);
  const [inspectedIndex, setInspectedIndex] = useState<number | null>(null);

  const alpha = 1 - confidence;

  // Stage 1 memo: dataset + landscape + FIM/Delta reference (never recomputes while streaming replicates!)
  const baseData = useMemo(() => {
    const ds = makeBootstrapDataset(baseModel, 'well-specified', 24, sigmaScale, seed);
    const opt = findBestFit(model, ds.tTrain, ds.yTrain, ds.sigmaTrain, bounds);
    const grid = sampleCostGrid(model, bounds, ds.tTrain, ds.yTrain, ds.sigmaTrain, 60);
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));
    const fim = computeFimAnalysis(model, opt.theta, ds.tTrain, ds.sigmaTrain);
    const dc = fimDeltaCostThreshold(confidence, 2);
    const fimEllipse = computeFimEllipse(opt.theta, fim.fim, dc, 120);
    const avgSig = ds.sigmaTrain[0] ?? 0.05;
    const deltaBand = computeDeltaMethodBand(model, opt.theta, fim.covariance, ds.tGrid, avgSig, confidence);
    const yFitGrid = predict(model, opt.theta, ds.tGrid);
    const yHatTrain = predict(model, opt.theta, ds.tTrain);

    // Steady Y-domain fixed to the dataset & ±2.4σ generative tube so playback & reset never bounce
    let yLo = Infinity;
    let yHi = -Infinity;
    const consider = (v: number) => {
      if (Number.isFinite(v)) {
        if (v < yLo) yLo = v;
        if (v > yHi) yHi = v;
      }
    };
    ds.yTrain.forEach(consider);
    ds.yTrueGrid.forEach(consider);
    yFitGrid.forEach((y) => {
      consider(y - 2.4 * avgSig);
      consider(y + 2.4 * avgSig);
    });
    deltaBand.confLower.forEach(consider);
    deltaBand.confUpper.forEach(consider);
    const pad = Math.max(0.1 * (yHi - yLo), 0.05);
    const ioYDomain: readonly [number, number] = [yLo - pad, yHi + pad];

    return {
      ds,
      opt,
      grid,
      contours,
      fim,
      fimEllipse,
      deltaBand,
      yFitGrid,
      yHatTrain,
      avgSig,
      ioYDomain,
    };
  }, [baseModel, model, bounds, sigmaScale, confidence, seed]);

  // Stateful unconstrained bootstrap stream (reset cleanly whenever dataset, model, bounds, or variant changes)
  const streamConfig = useMemo(
    () => ({
      model,
      observationPoints: baseData.ds.tTrain,
      data: baseData.ds.yTrain,
      sigma: baseData.ds.sigmaTrain,
      bounds,
      kind,
      tEval: baseData.ds.tGrid,
      seed: seed + 101,
      thetaHat: baseData.opt.theta,
      nHistBins: 24,
    }),
    [model, baseData.ds, bounds, kind, seed, baseData.opt.theta],
  );

  const streamRef = useRef<BootstrapStream | null>(null);
  const configKeyRef = useRef<object | null>(null);

  // Synchronous SSR-safe initialization pre-warmed to INITIAL_BOOTSTRAP_REPS
  if (configKeyRef.current !== streamConfig || streamRef.current === null) {
    const s = createBootstrapStream(streamConfig);
    s.advance(INITIAL_BOOTSTRAP_REPS);
    streamRef.current = s;
    configKeyRef.current = streamConfig;
  }

  useEffect(() => {
    setIsPlaying(false);
    setInspectedIndex(null);
    setStreamVersion((v) => v + 1);
  }, [streamConfig]);

  // Unconstrained continuous replicate draw loop
  useEffect(() => {
    if (!isPlaying) return undefined;
    const timer = window.setInterval(() => {
      const stream = streamRef.current;
      if (!stream) return;
      stream.advance(1);
      setStreamVersion((v) => v + 1);
    }, DRAW_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [isPlaying]);

  const snap = useMemo(
    () => {
      void streamConfig;
      void streamVersion;
      return streamRef.current!.snapshot(alpha, 450);
    },
    [streamConfig, streamVersion, alpha],
  );

  const recent = snap.recentReplicates;
  const activeRep = useMemo(() => {
    if (recent.length === 0) return null;
    if (inspectedIndex === null) return recent[recent.length - 1]!;
    return recent.find((r) => r.index === inspectedIndex) ?? recent[recent.length - 1]!;
  }, [recent, inspectedIndex]);

  const handleTogglePlay = () => {
    setIsPlaying((playing) => {
      if (!playing) {
        setInspectedIndex(null);
        // If starting from 0 replicates, draw 1 immediately for instant visual feedback
        if (streamRef.current && streamRef.current.count === 0) {
          streamRef.current.advance(1);
          setStreamVersion((v) => v + 1);
        }
      }
      return !playing;
    });
  };

  const handleNextReplicate = () => {
    setIsPlaying(false);
    const stream = streamRef.current;
    if (!stream) return;
    // If inspecting an earlier buffered replicate, step forward through history; otherwise draw +1 new replicate
    if (inspectedIndex !== null && recent.length > 0 && inspectedIndex < recent[recent.length - 1]!.index) {
      setInspectedIndex(inspectedIndex + 1);
      return;
    }
    stream.advance(1);
    setInspectedIndex(null);
    setStreamVersion((v) => v + 1);
  };

  const handleAddBatch = (nAdd: number) => {
    const stream = streamRef.current;
    if (!stream) return;
    stream.advance(nAdd);
    setInspectedIndex(null);
    setStreamVersion((v) => v + 1);
  };

  const handleResetStream = () => {
    setIsPlaying(false);
    const stream = streamRef.current;
    if (!stream) return;
    stream.reset();
    setInspectedIndex(null);
    setStreamVersion((v) => v + 1);
  };

  const isLocked = isPlaying;

  const scatterLayers: ScatterLayer[] =
    snap.samples.length > 0
      ? [
          {
            points: snap.samples,
            color: '#0f766e',
            radius: 2.6,
            opacity: 0.58,
          },
        ]
      : [];

  const paramPolylines: PolylineLayer[] =
    baseData.fimEllipse.length > 0
      ? [{ points: baseData.fimEllipse, color: '#db2777', width: 2.0, dashed: true }]
      : [];

  const marginals = useMemo<MarginalHistogramConfig>(
    () => ({
      binsX: snap.binsX,
      binsY: snap.binsY,
      refGaussianX: [baseData.opt.theta[0], baseData.fim.marginalStd[0]],
      refGaussianY: [baseData.opt.theta[1], baseData.fim.marginalStd[1]],
      color: '#0f766e',
      refColor: '#db2777',
    }),
    [snap.binsX, snap.binsY, baseData.opt.theta, baseData.fim.marginalStd],
  );

  const activeStep = STEP_META[step];
  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';

  const meanBootWidth =
    snap.predCiUpper.length > 0
      ? snap.predCiUpper.reduce((acc, hi, i) => acc + (hi - snap.predCiLower[i]!), 0) /
        snap.predCiUpper.length
      : NaN;
  const meanDeltaWidth =
    baseData.deltaBand.confUpper.reduce(
      (acc, hi, i) => acc + (hi - baseData.deltaBand.confLower[i]!),
      0,
    ) / Math.max(baseData.deltaBand.confUpper.length, 1);

  const minInspectIdx = recent.length > 0 ? recent[0]!.index : 0;
  const maxInspectIdx = recent.length > 0 ? recent[recent.length - 1]!.index : 0;

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Guided Derivation + Metrics (left) & Single Replicate Resampling View (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <h2>3A · Bootstrap Ensembles: Parametric, Residual &amp; Pairs</h2>

              <div className="m1-controls-bar is-stacked">
                <div className="chip-group" role="group" aria-label="Bootstrap derivation steps">
                  {(
                    [
                      [1, '1. Why Bootstrap?'],
                      [2, '2. Parametric'],
                      [3, '3. Residual'],
                      [4, '4. Pairs (Case)'],
                    ] as const
                  ).map(([s, label]) => (
                    <button
                      key={s}
                      type="button"
                      className={step === s ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => {
                        setStep(s);
                        if (s === 2 && kind !== 'parametric') {
                          setIsPlaying(false);
                          setKind('parametric');
                        }
                        if (s === 3 && kind !== 'residual') {
                          setIsPlaying(false);
                          setKind('residual');
                        }
                        if (s === 4 && kind !== 'pairs') {
                          setIsPlaying(false);
                          setKind('pairs');
                        }
                      }}
                    >
                      {label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => setStep((s) => (s === 4 ? 1 : ((s + 1) as BootStep)))}
                    title="Advance derivation step"
                  >
                    Step →
                  </button>
                </div>

                <div className="chip-group" role="group" aria-label="Replicate streaming controls">
                  <button
                    type="button"
                    className={
                      isPlaying
                        ? 'chip-btn is-accent is-fixed-play'
                        : 'chip-btn is-fixed-play'
                    }
                    onClick={handleTogglePlay}
                    title="Stream unlimited bootstrap replicates live"
                  >
                    {isPlaying ? '⏸ Pause' : '▶ Draw'}
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={handleNextReplicate}
                    title="Draw or step to the next single replicate"
                  >
                    Next b →
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => handleAddBatch(50)}
                    title="Instantly draw +50 bootstrap replicates"
                  >
                    +50
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => handleAddBatch(100)}
                    title="Instantly draw +100 bootstrap replicates"
                  >
                    +100
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={handleResetStream}
                    title="Clear all drawn replicates back to B = 0"
                  >
                    ↺ Reset
                  </button>
                </div>
              </div>

              <div className="m1-step-body">
                <div className="m1-eq-box">
                  <MathFormula tex={activeStep.tex} />
                </div>
                <p className="ws-subtitle">{activeStep.copy}</p>
              </div>

              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="metric-label">Replicates B</span>
                  <span className="metric-value">
                    {snap.count} · {KIND_LABELS[kind].split(' ')[0]}
                  </span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">
                    Boot σ({p0Sym}, {p1Sym})
                  </span>
                  <span className="metric-value">
                    {Number.isFinite(snap.paramStd[0]) && Number.isFinite(snap.paramStd[1])
                      ? `(${snap.paramStd[0].toFixed(2)}, ${snap.paramStd[1].toFixed(2)})`
                      : '(—, —)'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    1A FIM σ({p0Sym}, {p1Sym})
                  </span>
                  <span className="metric-value">
                    ({Number.isFinite(baseData.fim.marginalStd[0]) ? baseData.fim.marginalStd[0].toFixed(2) : '∞'},{' '}
                    {Number.isFinite(baseData.fim.marginalStd[1]) ? baseData.fim.marginalStd[1].toFixed(2) : '∞'})
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Boot / Delta Width</span>
                  <span className="metric-value">
                    {Number.isFinite(meanBootWidth) ? meanBootWidth.toFixed(3) : '—'} /{' '}
                    {meanDeltaWidth.toFixed(3)}
                  </span>
                </div>
              </div>
            </div>

            {/* Top-Right: Mechanistic visual of how D^(b) is generated */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Single Replicate{' '}
                  {activeRep ? (
                    <MathFormula tex={`b = ${activeRep.index}/${snap.count}`} />
                  ) : (
                    <MathFormula tex="B = 0" />
                  )}
                  : {KIND_LABELS[kind]} Resample <MathFormula tex="\mathcal{D}^{(b)}" /> → Refit
                </span>
              </div>
              <p className="viz-card-desc">
                {kind === 'pairs'
                  ? 'Draws (tₘ, yₘ) with replacement: hollow gray = skipped (0×), larger blue w/ halo = 2×–3×, then refits (indigo).'
                  : kind === 'residual'
                    ? 'Copies observed residual sticks (gray) onto ŷ (blue); amber & rose arcs spotlight two donor → recipient transfers.'
                    : 'Spawns Gaussian draws vertically off ŷ inside the ±1.96σ bell-curve tube (blue stems), then refits (indigo).'}
              </p>
              <div className="viz-plot-host">
                <BootstrapReplicatePlot
                  kind={kind}
                  xDomain={baseModel.inputDomain}
                  yDomain={baseData.ioYDomain}
                  tGrid={baseData.ds.tGrid}
                  yFitGrid={baseData.yFitGrid}
                  tTrain={baseData.ds.tTrain}
                  yTrain={baseData.ds.yTrain}
                  yHatTrain={baseData.yHatTrain}
                  sigmaNom={baseData.avgSig}
                  replicate={activeRep}
                />
              </div>
              <div className="viz-legend">
                {kind === 'parametric' ? (
                  <>
                    <span className="viz-legend-item">
                      <span className="swatch-band" style={{ background: '#2563eb' }} />
                      <MathFormula tex="\mathcal{N}(\hat{y},\sigma^2)" /> tube
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#2563eb' }} />
                      Draws <MathFormula tex="\mathcal{D}^{(b)}" />
                    </span>
                  </>
                ) : kind === 'residual' ? (
                  <>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="solid" color="#94a3b8" width={14} />
                      Obs. residuals
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="dashed" color="#d97706" width={18} />
                      Copied stick
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#2563eb' }} />
                      <MathFormula tex="\mathcal{D}^{(b)}" />
                    </span>
                  </>
                ) : (
                  <>
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#2563eb' }} />
                      Drawn (1×–3×)
                    </span>
                    <span className="viz-legend-item">
                      <span
                        className="swatch-dot"
                        style={{ background: '#ffffff', border: '1.5px solid #94a3b8' }}
                      />
                      Skipped (0×)
                    </span>
                  </>
                )}
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#0f766e" width={18} />
                  Fit <MathFormula tex="\hat{y}" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#4f46e5" width={18} />
                  Refit <MathFormula tex="b" />
                </span>
              </div>
            </figure>
          </div>

          {/* Bottom row: Parameter Space Cloud (left) & Prediction Space Spaghetti Band (right) */}
          <div className="ws-grid-2 m1-bottom-row is-tall">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Parameter Space: Bootstrap Refit Cloud (<MathFormula tex={`B=${snap.count}`} />)
                  vs. 1A FIM
                </span>
              </div>
              <p className="viz-card-desc">
                Each teal dot is one refit <MathFormula tex="\hat{\boldsymbol{\theta}}^{(b)}" />{' '}
                (active <MathFormula tex="b" /> in indigo); top &amp; right histograms accumulate
                live against the dashed pink 1A FIM Gaussian.
              </p>
              <div className="viz-plot-host">
                <CostLandscapePlot
                  costGrid={baseData.grid}
                  contours={baseData.contours}
                  bounds={bounds}
                  xLabel={p0Sym}
                  yLabel={p1Sym}
                  optimum={baseData.opt.theta}
                  showFold={Boolean(model.exchangeSymmetric)}
                  scatterLayers={scatterLayers}
                  polylines={paramPolylines}
                  marginals={marginals}
                  highlightPoint={activeRep?.theta ?? null}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#0f766e' }} />
                  Bootstrap refits
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#4f46e5' }} />
                  Active <MathFormula tex="\hat{\boldsymbol{\theta}}^{(b)}" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#db2777" />
                  1A FIM ({Math.round(confidence * 100)}%)
                </span>
              </div>
            </figure>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Input–Output Space: Spaghetti Ensemble &amp; Empirical{' '}
                  {Math.round(confidence * 100)}% Band
                </span>
              </div>
              <p className="viz-card-desc">
                Pointwise empirical quantiles weave the teal epistemic band vs. dashed pink 1B Delta
                bounds and the true curve.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={baseModel.inputDomain}
                  yDomain={baseData.ioYDomain}
                  height={374}
                  bands={
                    snap.predCiLower.length > 0
                      ? [
                          {
                            t: baseData.ds.tGrid,
                            lower: snap.predCiLower,
                            upper: snap.predCiUpper,
                            color: '#0f766e',
                            opacity: 0.24,
                          },
                        ]
                      : []
                  }
                  curves={[
                    ...snap.spaghettiCurves.map((yVals) => ({
                      t: baseData.ds.tGrid,
                      y: yVals,
                      color: '#0f766e',
                      width: 0.85,
                      opacity: 0.22,
                    })),
                    {
                      t: baseData.deltaBand.tEval,
                      y: baseData.deltaBand.confLower,
                      color: '#db2777',
                      width: 1.5,
                      dashed: true,
                    },
                    {
                      t: baseData.deltaBand.tEval,
                      y: baseData.deltaBand.confUpper,
                      color: '#db2777',
                      width: 1.5,
                      dashed: true,
                    },
                    {
                      t: baseData.ds.tGrid,
                      y: baseData.ds.yTrueGrid,
                      color: '#172b4d',
                      width: 1.8,
                      dashed: true,
                    },
                    ...(activeRep
                      ? [
                          {
                            t: baseData.ds.tGrid,
                            y: activeRep.curve,
                            color: '#4f46e5',
                            width: 2.1,
                          },
                        ]
                      : []),
                  ]}
                  points={[
                    {
                      t: baseData.ds.tTrain,
                      y: baseData.ds.yTrain,
                      color: '#c2410c',
                      radius: 2.9,
                      opacity: 0.85,
                    },
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#0f766e' }} />
                  Bootstrap band
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#4f46e5" />
                  Curve <MathFormula tex="b" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#db2777" />
                  1B Delta band
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#172b4d" />
                  True curve
                </span>
              </div>
            </figure>
          </div>
        </div>

        <aside className="interactive-sidebar">
          <ModelSelectorSidebar
            model={model}
            parameterization={paramMode}
            parameterBounds={bounds}
            sigmaScale={sigmaScale}
            disabled={isLocked}
            onSelectModel={onSelectModel}
            onSetParameterization={onSetParameterization}
            onSetParameterBound={onSetParameterBound}
            onResetParameterBounds={onResetParameterBounds}
            onSetSigmaScale={onSetSigmaScale}
            onReset={() => {
              onResetAll();
              setStep(1);
              setKind('pairs');
              setSeed(17);
              setIsPlaying(false);
              setInspectedIndex(null);
            }}
            selectId="m2-boot-model"
          />

          <div className={isLocked ? 'sidebar-card is-locked' : 'sidebar-card'}>
            <div className="sidebar-card-title">
              <span>Bootstrap Controls</span>
              {isLocked ? (
                <SidebarLockBadge />
              ) : (
                <button
                  type="button"
                  className="chip-btn"
                  style={{ textTransform: 'none', whiteSpace: 'nowrap' }}
                  onClick={() => setSeed((s) => s + 13)}
                  title="Draw a fresh dataset and bootstrap ensemble"
                >
                  Resample
                </button>
              )}
            </div>

            <div className="toggle-row">
              <span>Variant</span>
              <div className="chip-group">
                {(['parametric', 'residual', 'pairs'] as const).map((k) => (
                  <button
                    key={k}
                    type="button"
                    className={kind === k ? 'chip-btn is-accent' : 'chip-btn'}
                    disabled={isLocked}
                    onClick={() => setKind(k)}
                  >
                    {k === 'parametric' ? 'Param.' : k === 'residual' ? 'Resid.' : 'Pairs'}
                  </button>
                ))}
              </div>
            </div>

            <div className="toggle-row">
              <span>Confidence</span>
              <div className="chip-group">
                {[0.68, 0.9, 0.95].map((lvl) => (
                  <button
                    key={lvl}
                    type="button"
                    className={confidence === lvl ? 'chip-btn is-accent' : 'chip-btn'}
                    disabled={isLocked}
                    onClick={() => onSetConfidence(lvl)}
                  >
                    {Math.round(lvl * 100)}%
                  </button>
                ))}
              </div>
            </div>

            <label className="slider-row">
              <span>
                Inspect <MathFormula tex="b" />
              </span>
              <input
                type="range"
                min={minInspectIdx}
                max={Math.max(minInspectIdx, maxInspectIdx)}
                step={1}
                value={activeRep ? activeRep.index : minInspectIdx}
                disabled={isLocked || recent.length <= 1}
                onChange={(e) => setInspectedIndex(Number(e.target.value))}
              />
              <span className="slider-val">
                {activeRep ? `${activeRep.index}/${snap.count}` : '0/0'}
              </span>
            </label>
          </div>
        </aside>
      </div>
    </section>
  );
}
