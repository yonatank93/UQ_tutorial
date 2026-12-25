import { useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { BootstrapReplicatePlot } from '../../components/views/BootstrapReplicatePlot';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import type { PolylineLayer, ScatterLayer } from '../../components/views/CostLandscapePlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  computeDeltaMethodBand,
  computeFimAnalysis,
  computeFimEllipse,
  extractContours,
  fimDeltaCostThreshold,
  findBestFit,
  makeBootstrapDataset,
  predict,
  runBootstrap,
  sampleCostGrid,
} from '../../math';
import type { BootstrapKind } from '../../math';
import type { ParametricSharedProps } from './SubpageFimCurvature';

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
  const [nBoot, setNBoot] = useState(70);
  const [seed, setSeed] = useState(17);
  const [repIdx, setRepIdx] = useState(69);
  const [isAnimating, setIsAnimating] = useState(false);
  const [hasCompletedDraw, setHasCompletedDraw] = useState(true);

  const alpha = 1 - confidence;

  // Stage 1 memo: dataset + landscape + FIM/Delta reference + full bootstrap ensemble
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

    const boot = runBootstrap(
      model,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      bounds,
      kind,
      nBoot,
      ds.tGrid,
      seed + 101,
      alpha,
    );

    // Steady Y-domain across all replicates (including ±2σ parametric tube) so playback never bounces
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
      consider(y - 2.1 * avgSig);
      consider(y + 2.1 * avgSig);
    });
    deltaBand.confLower.forEach(consider);
    deltaBand.confUpper.forEach(consider);
    boot.predCiLower.forEach(consider);
    boot.predCiUpper.forEach(consider);
    boot.replicates.slice(0, 24).forEach((r) => r.yBoot.forEach(consider));
    const pad = Math.max(0.08 * (yHi - yLo), 0.05);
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
      boot,
      ioYDomain,
    };
  }, [baseModel, model, bounds, sigmaScale, confidence, kind, nBoot, seed, alpha]);

  const totalReps = Math.max(1, baseData.boot.replicates.length);
  const safeRepIdx = Math.min(totalReps - 1, Math.max(0, repIdx));

  // Snap to full ensemble when switching model, variant, or seed
  useEffect(() => {
    setIsAnimating(false);
    setHasCompletedDraw(true);
    setRepIdx(totalReps - 1);
  }, [model.id, paramMode, kind, seed, totalReps]);

  // Smooth replicate-draw playback
  useEffect(() => {
    if (!isAnimating) return undefined;
    const timer = window.setInterval(() => {
      setRepIdx((prev) => {
        if (prev >= totalReps - 1) {
          setIsAnimating(false);
          setHasCompletedDraw(true);
          return totalReps - 1;
        }
        return prev + 1;
      });
    }, 95);
    return () => window.clearInterval(timer);
  }, [isAnimating, totalReps]);

  const handleToggleAnimate = () => {
    if (isAnimating) {
      setIsAnimating(false);
      return;
    }
    setHasCompletedDraw(false);
    setRepIdx((prev) => (prev >= totalReps - 2 ? 0 : prev));
    setIsAnimating(true);
  };

  const activeRep = baseData.boot.replicates[safeRepIdx]!;
  const isProgressive = isAnimating || !hasCompletedDraw;
  const visibleCount = isProgressive ? safeRepIdx + 1 : totalReps;
  const visibleSamples = baseData.boot.samples.slice(0, visibleCount);
  const visibleSpaghetti = baseData.boot.replicates
    .slice(0, Math.min(visibleCount, 28))
    .map((r) => r.curve);

  const scatterLayers: ScatterLayer[] = [
    {
      points: visibleSamples,
      color: '#0f766e',
      radius: 2.7,
      opacity: 0.62,
    },
  ];

  const paramPolylines: PolylineLayer[] =
    baseData.fimEllipse.length > 0
      ? [{ points: baseData.fimEllipse, color: '#db2777', width: 2.0, dashed: true }]
      : [];

  const activeStep = STEP_META[step];
  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';

  const meanBootWidth =
    baseData.boot.predCiUpper.reduce((acc, hi, i) => acc + (hi - baseData.boot.predCiLower[i]!), 0) /
    Math.max(baseData.boot.predCiUpper.length, 1);
  const meanDeltaWidth =
    baseData.deltaBand.confUpper.reduce(
      (acc, hi, i) => acc + (hi - baseData.deltaBand.confLower[i]!),
      0,
    ) / Math.max(baseData.deltaBand.confUpper.length, 1);

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Guided Derivation + Metrics (left) & Single Replicate Resampling View (right) */}
          <div className="m1-top-row">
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
                        if (s === 2) setKind('parametric');
                        if (s === 3) setKind('residual');
                        if (s === 4) setKind('pairs');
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

                <div className="chip-group" role="group" aria-label="Replicate playback">
                  <button
                    type="button"
                    className={isAnimating ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={handleToggleAnimate}
                    title="Animate drawing bootstrap replicates one by one"
                  >
                    {isAnimating ? '⏸ Pause Draw' : '▶ Draw Replicates'}
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => {
                      setIsAnimating(false);
                      setHasCompletedDraw(false);
                      setRepIdx((prev) => (prev + 1) % totalReps);
                    }}
                    title="Inspect the next single replicate"
                  >
                    Next b →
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
                  <span className="metric-label">Active Variant</span>
                  <span className="metric-value">{KIND_LABELS[kind]}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">
                    Boot σ({p0Sym}, {p1Sym})
                  </span>
                  <span className="metric-value">
                    ({baseData.boot.paramStd[0].toFixed(2)}, {baseData.boot.paramStd[1].toFixed(2)})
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
                    {meanBootWidth.toFixed(3)} / {meanDeltaWidth.toFixed(3)}
                  </span>
                </div>
              </div>
            </div>

            {/* Top-Right: Mechanistic visual of how D^(b) is generated */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Single Replicate <MathFormula tex={`b = ${safeRepIdx + 1}/${totalReps}`} />:{' '}
                  {KIND_LABELS[kind]} Resample <MathFormula tex="\mathcal{D}^{(b)}" /> → Refit
                </span>
              </div>
              <p className="viz-card-desc">
                {kind === 'pairs'
                  ? 'Draws original (tₘ, yₘ) points with replacement: hollow gray = skipped (0×), larger blue w/ halo = drawn 2×–3×, then refits (indigo).'
                  : kind === 'residual'
                    ? 'Copies real observed residual sticks (gray) and pastes them onto ŷ (blue); amber & rose arcs spotlight two copied donor → recipient residuals.'
                    : 'Spawns fresh Gaussian draws vertically off the fitted curve ŷ inside the shaded ±1.96σ bell-curve tube (blue stems), then refits (indigo).'}
              </p>
              <div className="viz-plot-host" style={{ minHeight: 110 }}>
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
          <div className="ws-grid-2 m1-bottom-row">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Parameter Space: Bootstrap Refit Cloud ({visibleCount}/{totalReps}) vs. 1A FIM
                </span>
              </div>
              <p className="viz-card-desc">
                Each teal dot is one refit <MathFormula tex="\hat{\boldsymbol{\theta}}^{(b)}" />{' '}
                (active <MathFormula tex="b" /> in indigo); notice how the cloud tracks curved
                valleys beyond the dashed pink 1A FIM ellipse.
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
                  highlightPoint={activeRep.theta}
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
                Pointwise empirical quantiles of the refitted curves weave the teal epistemic band,
                compared against dashed pink 1B Delta bounds and the dashed true curve.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={baseModel.inputDomain}
                  yDomain={baseData.ioYDomain}
                  bands={[
                    {
                      t: baseData.boot.tEval,
                      lower: baseData.boot.predCiLower,
                      upper: baseData.boot.predCiUpper,
                      color: '#0f766e',
                      opacity: 0.24,
                    },
                  ]}
                  curves={[
                    ...visibleSpaghetti.map((yVals) => ({
                      t: baseData.boot.tEval,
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
                    {
                      t: baseData.boot.tEval,
                      y: activeRep.curve,
                      color: '#4f46e5',
                      width: 2.1,
                    },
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
            onSelectModel={onSelectModel}
            onSetParameterization={onSetParameterization}
            onSetParameterBound={onSetParameterBound}
            onResetParameterBounds={onResetParameterBounds}
            onSetSigmaScale={onSetSigmaScale}
            onReset={() => {
              onResetAll();
              setStep(1);
              setKind('pairs');
              setNBoot(70);
              setSeed(17);
              setIsAnimating(false);
              setHasCompletedDraw(true);
            }}
            selectId="m2-boot-model"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>Bootstrap Controls</span>
              <button
                type="button"
                className="chip-btn"
                style={{ textTransform: 'none', whiteSpace: 'nowrap' }}
                onClick={() => setSeed((s) => s + 13)}
                title="Draw a fresh dataset and bootstrap ensemble"
              >
                Resample
              </button>
            </div>

            <div className="toggle-row">
              <span>Variant</span>
              <div className="chip-group">
                {(['parametric', 'residual', 'pairs'] as const).map((k) => (
                  <button
                    key={k}
                    type="button"
                    className={kind === k ? 'chip-btn is-accent' : 'chip-btn'}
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
                    onClick={() => onSetConfidence(lvl)}
                  >
                    {Math.round(lvl * 100)}%
                  </button>
                ))}
              </div>
            </div>

            <label className="slider-row">
              <span>
                Replicates <MathFormula tex="B" />
              </span>
              <input
                type="range"
                min={30}
                max={120}
                step={10}
                value={nBoot}
                onChange={(e) => setNBoot(Number(e.target.value))}
              />
              <span className="slider-val">{nBoot}</span>
            </label>

            <label className="slider-row">
              <span>
                Inspect <MathFormula tex="b" />
              </span>
              <input
                type="range"
                min={0}
                max={totalReps - 1}
                step={1}
                value={safeRepIdx}
                onChange={(e) => {
                  setIsAnimating(false);
                  setHasCompletedDraw(false);
                  setRepIdx(Number(e.target.value));
                }}
              />
              <span className="slider-val">
                {safeRepIdx + 1}/{totalReps}
              </span>
            </label>
          </div>
        </aside>
      </div>
    </section>
  );
}
