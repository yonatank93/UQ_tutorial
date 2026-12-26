import { useCallback, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import type {
  DraggableMarkerConfig,
  MarginalCurveSeries,
  MarginalCurvesConfig,
  PolylineLayer,
} from '../../components/views/CostLandscapePlot';
import { LineChartPlot } from '../../components/views/LineChartPlot';
import {
  buildDefaultContourLevels,
  computeFimAnalysis,
  computeFimEllipse,
  computeNuisanceSlice,
  computeParameterProfile,
  extractContours,
  findBestFit,
  sampleCostGrid,
} from '../../math';
import { buildGaussianMarginal, buildProfileMarginal } from './marginalUtils';
import type { ParametricSharedProps } from './SubpageFimCurvature';

type ProfileStep = 1 | 2 | 3 | 4;

const STEP_META: Readonly<
  Record<ProfileStep, { readonly tex: string; readonly copy: ReactNode }>
> = {
  1: {
    tex: '\\Delta L_{\\mathrm{PL}}(\\theta_i) = \\min_{\\theta_{j \\neq i}} L(\\theta_i, \\theta_{j \\neq i}) - L(\\hat{\\boldsymbol{\\theta}})',
    copy: (
      <>
        <strong>Goal:</strong> Part 1A approximated <MathFormula tex="L(\boldsymbol{\theta})" /> as
        a symmetric parabola, which fails on curved banana valleys. <strong>Profile Likelihood</strong>{' '}
        stays on the exact nonlinear loss surface: fix <MathFormula tex="\theta_i" /> and re-optimize
        the nuisance parameter <MathFormula tex="\theta_{j \neq i}" /> to stay on the lowest-loss
        valley floor.
      </>
    ),
  },
  2: {
    tex: '\\text{At each } \\theta_i^{\\mathrm{probe}}: \\quad \\hat{\\theta}_{j \\neq i}(\\theta_i^{\\mathrm{probe}}) = \\arg\\min_{\\theta_{j \\neq i}} L(\\theta_i^{\\mathrm{probe}}, \\theta_{j \\neq i})',
    copy: (
      <>
        <strong>How It&apos;s Computed:</strong> Click <strong>▶ Sweep</strong> (or drag on Parameter
        Space): an indigo slice cuts across 2-D space (bottom-left), the 1-D optimizer finds the
        lowest teal point along that slice (top-right), and records its height on the profile curve
        (bottom-right).
      </>
    ),
  },
  3: {
    tex: '\\Delta L_{\\mathrm{PL}}(\\theta_i) \\le \\Delta L_{1-\\alpha}^{(1\\mathrm{D})} = \\tfrac{1}{2}\\chi^2_{1,1-\\alpha} = \\tfrac{1}{2} z_{\\alpha/2}^2',
    copy: (
      <>
        <strong>Wilks&apos; 1-D Threshold:</strong> Crossings with the amber dashed threshold (0.50
        at 68%, 1.92 at 95%) give exact <strong>asymmetric</strong> confidence intervals—and unlike
        1A&apos;s FIM ellipse, the interval is strictly <strong>invariant</strong> under Raw{' '}
        <MathFormula tex="\leftrightarrow" /> Log reparameterization.
      </>
    ),
  },
  4: {
    tex: '\\text{Crosses both} \\Rightarrow \\text{Identifiable} \\quad|\\quad \\text{Open side} \\Rightarrow \\text{Practical} \\quad|\\quad \\text{Flat} \\Rightarrow \\text{Structural}',
    copy: (
      <>
        <strong>Identifiability:</strong> Raise <MathFormula tex="\sigma\times" /> on{' '}
        <strong>Rational</strong> or <strong>Two-Exponential</strong>: if{' '}
        <MathFormula tex="\Delta L_{\mathrm{PL}}" /> stays below the Wilks line on one or both
        sides, <MathFormula tex="\theta_i" /> is <em>practically unidentifiable</em> (too noisy for
        finite bounds); a flat zero curve means <em>structural unidentifiability</em>.
      </>
    ),
  },
};

function formatBound(v: number | null): string {
  if (v === null || !Number.isFinite(v)) return '∞';
  return v.toFixed(2);
}

export function SubpageParamProfile({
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
  const [step, setStep] = useState<ProfileStep>(1);
  const [paramIndex, setParamIndex] = useState<0 | 1>(0);
  const [cursorIdx, setCursorIdx] = useState(27);
  const [isAnimating, setIsAnimating] = useState(false);
  const [hasCompletedSweep, setHasCompletedSweep] = useState(true);
  const [showFimRef, setShowFimRef] = useState(true);

  const obsT = model.defaultObservationPoints;
  const obsData = model.defaultData;
  const sigma = useMemo(() => model.defaultSigma.map((s) => s * sigmaScale), [model, sigmaScale]);

  // Stage 1 memo: 2-D landscape, FIM reference, and full Parameter Profile sweep
  const baseData = useMemo(() => {
    const opt = findBestFit(model, obsT, obsData, sigma, bounds);
    const grid = sampleCostGrid(model, bounds, obsT, obsData, sigma, 62);
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));
    const fim = computeFimAnalysis(model, opt.theta, obsT, sigma);
    const profile = computeParameterProfile(
      model,
      paramIndex,
      opt.theta,
      obsT,
      obsData,
      sigma,
      bounds,
      confidence,
      55,
    );
    const otherProfile = computeParameterProfile(
      model,
      paramIndex === 0 ? 1 : 0,
      opt.theta,
      obsT,
      obsData,
      sigma,
      bounds,
      confidence,
      45,
    );
    // 1-D Wilks threshold FIM ellipse so ellipse width directly matches the 1-D FIM parabola
    const fimEllipse = computeFimEllipse(opt.theta, fim.fim, profile.thresholdDeltaCost, 120);
    const yMaxProfile = Math.max(profile.thresholdDeltaCost * 2.6, 5.2);
    return { opt, grid, contours, fim, profile, otherProfile, fimEllipse, yMaxProfile };
  }, [model, obsT, obsData, sigma, bounds, paramIndex, confidence]);

  const nGrid = baseData.profile.grid.length;
  const safeCursor = Math.min(nGrid - 1, Math.max(0, cursorIdx));

  // Center probe on optimum when switching model, mode, or profiled axis
  useEffect(() => {
    setIsAnimating(false);
    setHasCompletedSweep(true);
    const center = Math.floor(nGrid / 2);
    setCursorIdx(center);
  }, [model.id, paramMode, paramIndex, nGrid]);

  // Smooth sweep animation stepping left -> right across the profiled axis
  useEffect(() => {
    if (!isAnimating) return undefined;
    const timer = window.setInterval(() => {
      setCursorIdx((prev) => {
        if (prev >= nGrid - 1) {
          setIsAnimating(false);
          setHasCompletedSweep(true);
          return nGrid - 1;
        }
        return prev + 1;
      });
    }, 65);
    return () => window.clearInterval(timer);
  }, [isAnimating, nGrid]);

  const handleToggleAnimate = () => {
    if (isAnimating) {
      setIsAnimating(false);
      return;
    }
    setHasCompletedSweep(false);
    setCursorIdx((prev) => (prev >= nGrid - 2 ? 0 : prev));
    setIsAnimating(true);
  };

  // Stage 2 memo (fast): 1-D nuisance slice at the active probe cursor
  const probeVal = baseData.profile.grid[safeCursor]!;
  const probePt = baseData.profile.nuisancePath[safeCursor]!;
  const probeDeltaL = baseData.profile.deltaCost[safeCursor]!;
  const nuisanceIdx: 0 | 1 = paramIndex === 0 ? 1 : 0;

  const nuisanceSlice = useMemo(
    () =>
      computeNuisanceSlice(
        model,
        paramIndex,
        probeVal,
        baseData.opt.theta,
        baseData.profile.minCost,
        obsT,
        obsData,
        sigma,
        bounds,
        probePt[nuisanceIdx],
        75,
      ),
    [model, paramIndex, probeVal, baseData.opt.theta, baseData.profile.minCost, obsT, obsData, sigma, bounds, probePt, nuisanceIdx],
  );

  const handleDragProbe = useCallback(
    (nextPt: readonly [number, number]) => {
      setIsAnimating(false);
      setHasCompletedSweep(true);
      const targetVal = nextPt[paramIndex];
      let bestIdx = 0;
      let bestDist = Infinity;
      const g = baseData.profile.grid;
      for (let i = 0; i < g.length; i += 1) {
        const d = Math.abs(g[i]! - targetVal);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      setCursorIdx(bestIdx);
    },
    [paramIndex, baseData.profile.grid],
  );

  const draggableProbeMarker = useMemo<DraggableMarkerConfig>(
    () => ({
      pt: probePt,
      color: '#4f46e5',
      shape: 'circle',
      allowCanvasDrag: true,
      ariaLabel: 'Drag across Parameter Space to sweep the profile slice',
      onChange: handleDragProbe,
    }),
    [probePt, handleDragProbe],
  );

  const pSym = model.parameters[paramIndex]?.symbol ?? 'θ₁';
  const nSym = model.parameters[nuisanceIdx]?.symbol ?? 'θ₂';
  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';
  const activeStep = STEP_META[step];

  // Build clean 2-D overlays for Parameter Space
  const sliceLinePoints: readonly [readonly [number, number], readonly [number, number]] =
    paramIndex === 0
      ? [
          [probeVal, bounds[1][0]],
          [probeVal, bounds[1][1]],
        ]
      : [
          [bounds[0][0], probeVal],
          [bounds[0][1], probeVal],
        ];

  const isProgressive = isAnimating || !hasCompletedSweep;
  const tracedPath = isProgressive
    ? baseData.profile.nuisancePath.slice(0, safeCursor + 1)
    : baseData.profile.nuisancePath;

  const paramPolylines: PolylineLayer[] = [
    ...(showFimRef && baseData.fimEllipse.length > 0
      ? [{ points: baseData.fimEllipse, color: '#db2777', width: 1.75, dashed: true }]
      : []),
    ...(isProgressive
      ? [
          {
            points: baseData.profile.nuisancePath,
            color: '#0f766e',
            width: 1.4,
            opacity: 0.25,
          },
        ]
      : []),
    { points: tracedPath, color: '#0f766e', width: 2.5 },
    // Active sweep slice cutting through Parameter Space
    { points: sliceLinePoints, color: '#4f46e5', width: 1.85, dashed: true },
  ];

  const marginalCurves = useMemo<MarginalCurvesConfig>(() => {
    const profX = paramIndex === 0 ? baseData.profile : baseData.otherProfile;
    const profY = paramIndex === 1 ? baseData.profile : baseData.otherProfile;
    const buildAxisSeries = (
      axis: 0 | 1,
      prof: typeof profX,
      isActiveAxis: boolean,
    ): MarginalCurveSeries[] => {
      const series: MarginalCurveSeries[] = [];
      if (isActiveAxis && isProgressive) {
        series.push({
          id: 'prof-ghost',
          points: buildProfileMarginal(prof),
          color: '#0f766e',
          width: 1.2,
          opacity: 0.24,
        });
        series.push({
          id: 'prof',
          points: buildProfileMarginal(prof, safeCursor + 1),
          color: '#0f766e',
          width: 1.8,
          fillOpacity: 0.14,
        });
      } else {
        series.push({
          id: 'prof',
          points: buildProfileMarginal(prof),
          color: '#0f766e',
          width: isActiveAxis ? 1.85 : 1.55,
          fillOpacity: isActiveAxis ? 0.14 : 0.08,
          opacity: isActiveAxis ? 0.96 : 0.78,
        });
      }
      if (showFimRef) {
        series.push({
          id: 'fim',
          points: buildGaussianMarginal(
            baseData.opt.theta[axis],
            baseData.fim.marginalStd[axis],
            bounds[axis],
          ),
          color: '#db2777',
          width: 1.5,
          dashArray: '5 3',
        });
      }
      return series;
    };
    return {
      curvesX: buildAxisSeries(0, profX, paramIndex === 0),
      curvesY: buildAxisSeries(1, profY, paramIndex === 1),
      title: 'Rel. Profile',
      subtitle: 'exp(−ΔL)',
    };
  }, [
    paramIndex,
    baseData.profile,
    baseData.otherProfile,
    baseData.opt.theta,
    baseData.fim.marginalStd,
    bounds,
    isProgressive,
    safeCursor,
    showFimRef,
  ]);

  // Build progressive profile curve for Bottom-Right
  const sweptGrid = isProgressive
    ? baseData.profile.grid.slice(0, safeCursor + 1)
    : baseData.profile.grid;
  const sweptDeltaL = isProgressive
    ? baseData.profile.deltaCost.slice(0, safeCursor + 1)
    : baseData.profile.deltaCost;

  const fimMargSd = baseData.fim.marginalStd[paramIndex];
  const zCrit = Math.sqrt(2 * baseData.profile.thresholdDeltaCost);
  const fimHalfWidth = Number.isFinite(fimMargSd) ? zCrit * fimMargSd : Infinity;
  const profLo = baseData.profile.ciLower;
  const profHi = baseData.profile.ciUpper;
  const ciSpan =
    profLo !== null || profHi !== null
      ? {
          start: profLo ?? bounds[paramIndex][0],
          end: profHi ?? bounds[paramIndex][1],
          color: '#0f766e',
        }
      : null;

  const sliceYMax = baseData.yMaxProfile;

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Guided Derivation + Metrics (left) & Inner 1-D Nuisance Optimization Slice (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <div className="ws-header">
                <h2>2A · Parameter Profile Likelihood &amp; Identifiability</h2>
                <span
                  className={`status-pill ${
                    baseData.profile.identifiability === 'identifiable'
                      ? 'is-ok'
                      : baseData.profile.identifiability === 'practically-unidentifiable'
                        ? 'is-warn'
                        : 'is-bad'
                  }`}
                >
                  {baseData.profile.identifiability.replace('-', ' ')}
                </span>
              </div>

              <div className="m1-controls-bar is-stacked">
                <div className="chip-group" role="group" aria-label="Profile derivation steps">
                  {(
                    [
                      [1, '1. Why Profile?'],
                      [2, '2. Sweep Algorithm'],
                      [3, '3. Wilks CI'],
                      [4, '4. Identifiability'],
                    ] as const
                  ).map(([s, label]) => (
                    <button
                      key={s}
                      type="button"
                      className={step === s ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => setStep(s)}
                    >
                      {label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => setStep((s) => (s === 4 ? 1 : ((s + 1) as ProfileStep)))}
                    title="Advance derivation step"
                  >
                    Step →
                  </button>
                </div>

                <div className="chip-group" role="group" aria-label="Sweep animation">
                  <button
                    type="button"
                    className={isAnimating ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={handleToggleAnimate}
                    title="Animate sweeping the probe slice across the profiled parameter"
                  >
                    {isAnimating ? '⏸ Pause Sweep' : `▶ Sweep ${pSym}`}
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
                  <span className="metric-label">Probe {pSym}</span>
                  <span className="metric-value">{probeVal.toFixed(2)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Profile <MathFormula tex="\Delta L_{\mathrm{PL}}" />
                  </span>
                  <span className="metric-value">{probeDeltaL.toFixed(2)}</span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">
                    Exact {Math.round(confidence * 100)}% CI
                  </span>
                  <span className="metric-value">
                    [{formatBound(profLo)}, {formatBound(profHi)}]
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    1A FIM {Math.round(confidence * 100)}% CI
                  </span>
                  <span className="metric-value">
                    {Number.isFinite(fimHalfWidth)
                      ? `[${(baseData.opt.theta[paramIndex] - fimHalfWidth).toFixed(2)}, ${(baseData.opt.theta[paramIndex] + fimHalfWidth).toFixed(2)}]`
                      : '[-∞, ∞]'}
                  </span>
                </div>
              </div>
            </div>

            {/* Top-Right: Inner 1-D optimization along the active vertical/horizontal slice */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Inner 1-D Minimization Along Slice {pSym} = {probeVal.toFixed(2)}
                </span>
              </div>
              <p className="viz-card-desc">
                1-D loss along the indigo slice: the optimizer finds the lowest teal point over{' '}
                {nSym}, setting <MathFormula tex="\Delta L_{\mathrm{PL}}" /> below.
              </p>
              <div className="viz-plot-host">
                <LineChartPlot
                  height={220}
                  xDomain={bounds[nuisanceIdx]}
                  yDomain={[0, sliceYMax]}
                  xLabel={`Nuisance ${nSym}`}
                  yLabel="ΔL along slice"
                  hLines={[
                    {
                      y: baseData.profile.thresholdDeltaCost,
                      color: '#d97706',
                      dashed: true,
                      label: `Wilks ΔL = ${baseData.profile.thresholdDeltaCost.toFixed(2)}`,
                    },
                  ]}
                  vLines={[
                    {
                      x: nuisanceSlice.optimalNuisance,
                      color: '#0f766e',
                      dashed: true,
                    },
                  ]}
                  lines={[
                    {
                      x: nuisanceSlice.nuisanceGrid,
                      y: nuisanceSlice.deltaLoss,
                      color: '#4f46e5',
                      width: 2.2,
                    },
                  ]}
                  scatters={[
                    {
                      x: [nuisanceSlice.optimalNuisance],
                      y: [Math.min(sliceYMax, nuisanceSlice.optimalDeltaLoss)],
                      color: '#0f766e',
                      radius: 5.2,
                      opacity: 1,
                    },
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#4f46e5" />
                  Slice <MathFormula tex="\Delta L" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#0f766e' }} />
                  Valley min <MathFormula tex="\Delta L_{\mathrm{PL}}" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#d97706" />
                  Wilks <MathFormula tex="\tfrac{1}{2}\chi^2_1" />
                </span>
              </div>
            </figure>
          </div>

          {/* Bottom row: 2-D Parameter Space (left) & 1-D Profile Likelihood Curve (right) */}
          <div className="ws-grid-2 m1-bottom-row is-tall">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Parameter Space: Active Slice &amp; Curved Valley Ridge
                </span>
              </div>
              <p className="viz-card-desc">
                Drag across the plot (or click ▶ Sweep) to slide the indigo slice; top &amp; right
                strips compare relative profile likelihood{' '}
                <MathFormula tex={String.raw`e^{-\Delta L_{\mathrm{PL}}}`} /> against 1A FIM.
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
                  polylines={paramPolylines}
                  marginalCurves={marginalCurves}
                  draggableMarker={draggableProbeMarker}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f766e" />
                  Valley ridge
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#4f46e5" />
                  Active slice
                </span>
                {showFimRef ? (
                  <span className="viz-legend-item">
                    <LegendSwatch kind="dashed" color="#db2777" />
                    1A FIM ellipse
                  </span>
                ) : null}
              </div>
            </figure>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  1-D Profile Likelihood <MathFormula tex="\Delta L_{\mathrm{PL}}" /> ({pSym}) vs.
                  Local FIM Parabola
                </span>
              </div>
              <p className="viz-card-desc">
                Each point records the top-right slice minimum; shaded teal marks the exact{' '}
                {Math.round(confidence * 100)}% CI below the amber Wilks line.
              </p>
              <div className="viz-plot-host">
                <LineChartPlot
                  height={374}
                  xDomain={bounds[paramIndex]}
                  yDomain={[0, baseData.yMaxProfile]}
                  xLabel={pSym}
                  yLabel="ΔL_PL"
                  xSpan={ciSpan}
                  hLines={[
                    {
                      y: baseData.profile.thresholdDeltaCost,
                      color: '#d97706',
                      dashed: true,
                      label: `${Math.round(confidence * 100)}% Wilks = ${baseData.profile.thresholdDeltaCost.toFixed(2)}`,
                    },
                  ]}
                  vLines={[
                    {
                      x: probeVal,
                      color: '#4f46e5',
                      dashed: true,
                      label: `${probeVal.toFixed(2)}`,
                    },
                  ]}
                  lines={[
                    ...(showFimRef
                      ? [
                          {
                            x: baseData.profile.grid,
                            y: baseData.profile.quadraticDeltaCost,
                            color: '#db2777',
                            width: 1.8,
                            dashed: true,
                          },
                        ]
                      : []),
                    ...(isProgressive
                      ? [
                          {
                            x: baseData.profile.grid,
                            y: baseData.profile.deltaCost,
                            color: '#0f766e',
                            width: 1.4,
                            opacity: 0.22,
                          },
                        ]
                      : []),
                    {
                      x: sweptGrid,
                      y: sweptDeltaL,
                      color: '#0f766e',
                      width: 2.5,
                    },
                  ]}
                  scatters={[
                    {
                      x: [probeVal],
                      y: [Math.min(baseData.yMaxProfile, probeDeltaL)],
                      color: '#4f46e5',
                      radius: 5.2,
                      opacity: 1,
                    },
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f766e" />
                  Profile <MathFormula tex="\Delta L_{\mathrm{PL}}" />
                </span>
                {showFimRef ? (
                  <span className="viz-legend-item">
                    <LegendSwatch kind="dashed" color="#db2777" />
                    1A FIM parabola
                  </span>
                ) : null}
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#d97706" />
                  Wilks threshold
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#0f766e' }} />
                  Exact CI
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
              setParamIndex(0);
              setIsAnimating(false);
              setHasCompletedSweep(true);
              setShowFimRef(true);
            }}
            selectId="m2-prof-model"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>Profile Controls</span>
              <button
                type="button"
                className={isAnimating ? 'chip-btn is-accent' : 'chip-btn'}
                style={{ textTransform: 'none', whiteSpace: 'nowrap' }}
                onClick={handleToggleAnimate}
              >
                {isAnimating ? '⏸ Pause' : '▶ Animate'}
              </button>
            </div>

            <div className="toggle-row">
              <span>Profile axis</span>
              <div className="chip-group">
                {([0, 1] as const).map((idx) => (
                  <button
                    key={idx}
                    type="button"
                    className={paramIndex === idx ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => setParamIndex(idx)}
                  >
                    {model.parameters[idx]?.symbol ?? `θ${idx + 1}`}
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
              <span>Probe {pSym}</span>
              <input
                type="range"
                min={0}
                max={nGrid - 1}
                step={1}
                value={safeCursor}
                onChange={(e) => {
                  setIsAnimating(false);
                  setHasCompletedSweep(true);
                  setCursorIdx(Number(e.target.value));
                }}
              />
              <span className="slider-val">{probeVal.toFixed(2)}</span>
            </label>

            <label className="toggle-row">
              <span>Show 1A FIM reference</span>
              <input
                type="checkbox"
                checked={showFimRef}
                onChange={(e) => setShowFimRef(e.target.checked)}
              />
            </label>
          </div>
        </aside>
      </div>
    </section>
  );
}
