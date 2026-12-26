import { useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import type { MarginalCurvesConfig, PolylineLayer } from '../../components/views/CostLandscapePlot';
import { LineChartPlot } from '../../components/views/LineChartPlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  chainContourSegments,
  computeDeltaMethodBand,
  computeFimAnalysis,
  computeParameterProfile,
  computePredictionProfile,
  extractContours,
  findBestFit,
  sampleCostGrid,
  samplePredictionGrid,
} from '../../math';
import { buildGaussianMarginal, buildProfileMarginal } from './marginalUtils';
import type { ParametricSharedProps } from './SubpageFimCurvature';

type PredProfileStep = 1 | 2 | 3 | 4;

const STEP_META: Readonly<
  Record<PredProfileStep, { readonly tex: string; readonly copy: ReactNode }>
> = {
  1: {
    tex: '\\Delta L_{\\mathrm{PPL}}(q) = \\min_{\\boldsymbol{\\theta}:\\, f(t^*;\\boldsymbol{\\theta}) = q} L(\\boldsymbol{\\theta}) - L(\\hat{\\boldsymbol{\\theta}})',
    copy: (
      <>
        <strong>Interpretation:</strong> <MathFormula tex="\Delta L_{\mathrm{PPL}}(q)" /> is the{' '}
        <em>minimum fit penalty on the observed data</em> required to force the curve through{' '}
        <MathFormula tex="y(t^*) = q" />. Unlike 1B&apos;s linearized Delta band, it stays exact on
        the nonlinear loss surface and respects physical walls.
      </>
    ),
  },
  2: {
    tex: '\\text{Fix } f(t^*;\\boldsymbol{\\theta}) = q^{\\mathrm{probe}} \\;\\longrightarrow\\; \\text{minimize } L(\\boldsymbol{\\theta}) \\text{ along the iso-prediction curve}',
    copy: (
      <>
        <strong>How It&apos;s Computed:</strong> Just as 2A minimized along a straight{' '}
        <MathFormula tex="\theta_i" /> line, 2B minimizes along the curved{' '}
        <strong>iso-prediction contour</strong> <MathFormula tex="f(t^*;\boldsymbol{\theta}) = q" />{' '}
        (solid indigo in bottom-left). Click <strong>▶ Sweep q</strong> to watch the constrained
        minimum trace the teal path!
      </>
    ),
  },
  3: {
    tex: '\\Delta L_{\\mathrm{PPL}}(q) \\le \\tfrac{1}{2}\\chi^2_{1,1-\\alpha} \\quad \\text{vs.} \\quad \\Delta L_{\\mathrm{Delta}}(q) = \\frac{(q - \\hat{q})^2}{2\\,\\sigma_{\\mathrm{epi}}^2(t^*)}',
    copy: (
      <>
        <strong>Exact vs. 1B Delta:</strong> Bottom-right compares the exact teal profile curve
        against 1B&apos;s dashed pink Delta parabola. Notice how physical positivity (e.g.,{' '}
        <MathFormula tex="y > 0" />) creates asymmetric steep walls that Delta misses!
      </>
    ),
  },
  4: {
    tex: '\\text{Unidentifiable } \\boldsymbol{\\theta} \\;\\;\\not\\!\\!\\implies\\;\\; \\text{unbounded } f(t^*;\\boldsymbol{\\theta})',
    copy: (
      <>
        <strong>Sloppy Params, Sharp Predictions:</strong> Crank <MathFormula tex="\sigma\times" />{' '}
        up to <MathFormula tex="2.5\times" /> on <strong>Rational</strong> or{' '}
        <strong>Two-Exponential</strong>: even when bare parameters turn unidentifiable in 2A, the
        teal exact prediction CI (top-right) stays physically bounded!
      </>
    ),
  },
};

function formatVal(v: number | null): string {
  if (v === null || !Number.isFinite(v)) return '∞';
  return v.toFixed(3);
}

/** Break optimal parameter path whenever symmetry-fold jumps occur so no stray chords cross the plot */
function splitJumpPath(
  pts: readonly (readonly [number, number])[],
  maxJump: number,
): (readonly (readonly [number, number])[])[] {
  const chunks: [number, number][][] = [];
  let cur: [number, number][] = [];
  for (const pt of pts) {
    if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
      if (cur.length >= 2) chunks.push(cur);
      cur = [];
      continue;
    }
    if (cur.length > 0) {
      const prev = cur[cur.length - 1]!;
      if (Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) > maxJump) {
        if (cur.length >= 2) chunks.push(cur);
        cur = [];
      }
    }
    cur.push([pt[0], pt[1]]);
  }
  if (cur.length >= 2) chunks.push(cur);
  return chunks;
}

export function SubpagePredProfile({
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
  const [step, setStep] = useState<PredProfileStep>(1);
  const [tStar, setTStar] = useState<number>(() => {
    const [a, b] = model.inputDomain;
    return a + 0.62 * (b - a);
  });
  const [qIdx, setQIdx] = useState(16);
  const [isAnimating, setIsAnimating] = useState(false);
  const [hasCompletedSweep, setHasCompletedSweep] = useState(true);

  useEffect(() => {
    const [a, b] = model.inputDomain;
    setTStar(a + 0.62 * (b - a));
  }, [model.id, model.inputDomain]);

  const obsT = model.defaultObservationPoints;
  const obsData = model.defaultData;
  const sigma = useMemo(() => model.defaultSigma.map((s) => s * sigmaScale), [model, sigmaScale]);
  const [domLo, domHi] = model.inputDomain;
  const clampedTStar = Math.min(domHi, Math.max(domLo, tStar));

  // Stage 1 memo: landscape, prediction surface f(t*; theta), Delta Method reference, and full PPL sweep
  const baseData = useMemo(() => {
    const opt = findBestFit(model, obsT, obsData, sigma, bounds);
    const grid = sampleCostGrid(model, bounds, obsT, obsData, sigma, 60);
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));
    const fim = computeFimAnalysis(model, opt.theta, obsT, sigma);
    const paramProf0 = computeParameterProfile(
      model,
      0,
      opt.theta,
      obsT,
      obsData,
      sigma,
      bounds,
      confidence,
      45,
    );
    const paramProf1 = computeParameterProfile(
      model,
      1,
      opt.theta,
      obsT,
      obsData,
      sigma,
      bounds,
      confidence,
      45,
    );
    const predProfile = computePredictionProfile(
      model,
      clampedTStar,
      opt.theta,
      obsT,
      obsData,
      sigma,
      bounds,
      confidence,
      45,
    );
    const predGrid = samplePredictionGrid(model, clampedTStar, bounds, 48);

    const tEval = Array.from(
      { length: 84 },
      (_, i) => domLo + ((domHi - domLo) * i) / 83,
    );
    const avgSig = sigma.reduce((a, b) => a + b, 0) / sigma.length;
    const deltaBand = computeDeltaMethodBand(model, opt.theta, fim.covariance, tEval, avgSig, confidence);
    const starDelta = computeDeltaMethodBand(model, opt.theta, fim.covariance, [clampedTStar], avgSig, confidence);
    const deltaEpStd = starDelta.epistemicStd[0] ?? 0;
    const deltaParabola = predProfile.qGrid.map((q) =>
      deltaEpStd > 1e-12 ? 0.5 * ((q - predProfile.qHat) / deltaEpStd) ** 2 : Infinity,
    );

    // Filter finite optimal points for tracing clean valley path
    const validIndices: number[] = [];
    for (let i = 0; i < predProfile.qGrid.length; i += 1) {
      if (Number.isFinite(predProfile.deltaCost[i])) validIndices.push(i);
    }

    const yMax = Math.max(predProfile.thresholdDeltaCost * 2.6, 5.2);
    const maxJump = 0.36 * Math.max(bounds[0][1] - bounds[0][0], bounds[1][1] - bounds[1][0]);

    // Fixed Y-domain across the entire q sweep so the Input-Output plot never jitters during animation
    let yLo = Infinity;
    let yHi = -Infinity;
    const considerY = (v: number) => {
      if (Number.isFinite(v)) {
        if (v < yLo) yLo = v;
        if (v > yHi) yHi = v;
      }
    };
    deltaBand.confLower.forEach(considerY);
    deltaBand.confUpper.forEach(considerY);
    deltaBand.mean.forEach(considerY);
    obsData.forEach((y, i) => {
      considerY(y - sigma[i]!);
      considerY(y + sigma[i]!);
    });
    considerY(predProfile.qGrid[0]!);
    considerY(predProfile.qGrid[predProfile.qGrid.length - 1]!);
    const yPad = Math.max(0.08 * (yHi - yLo), 0.05);
    const ioYDomain: readonly [number, number] = [yLo - yPad, yHi + yPad];

    return {
      opt,
      grid,
      contours,
      fim,
      paramProf0,
      paramProf1,
      predProfile,
      predGrid,
      deltaBand,
      starDelta,
      deltaParabola,
      validIndices,
      yMax,
      maxJump,
      ioYDomain,
    };
  }, [model, obsT, obsData, sigma, bounds, clampedTStar, confidence, domLo, domHi]);

  const nQ = baseData.predProfile.qGrid.length;

  // Center q probe near qHat when switching model, t*, or scale
  useEffect(() => {
    setIsAnimating(false);
    setHasCompletedSweep(true);
    let best = Math.floor(nQ / 2);
    let bestDist = Infinity;
    for (let i = 0; i < nQ; i += 1) {
      const d = Math.abs(baseData.predProfile.qGrid[i]! - baseData.predProfile.qHat);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    setQIdx(best);
  }, [model.id, paramMode, clampedTStar, nQ, baseData.predProfile.qGrid, baseData.predProfile.qHat]);

  // Smooth sweep animation across candidate predictions q
  useEffect(() => {
    if (!isAnimating) return undefined;
    const timer = window.setInterval(() => {
      setQIdx((prev) => {
        if (prev >= nQ - 1) {
          setIsAnimating(false);
          setHasCompletedSweep(true);
          return nQ - 1;
        }
        return prev + 1;
      });
    }, 85);
    return () => window.clearInterval(timer);
  }, [isAnimating, nQ]);

  const handleToggleAnimate = () => {
    if (isAnimating) {
      setIsAnimating(false);
      return;
    }
    setHasCompletedSweep(false);
    setQIdx((prev) => (prev >= nQ - 2 ? 0 : prev));
    setIsAnimating(true);
  };

  const safeQIdx = Math.min(nQ - 1, Math.max(0, qIdx));
  const qProbe = baseData.predProfile.qGrid[safeQIdx]!;
  const qDeltaL = baseData.predProfile.deltaCost[safeQIdx]!;
  const qOptTheta = baseData.predProfile.optimalThetas[safeQIdx]!;

  // Stage 2 memo (fast): extract curved iso-prediction contour f(t*; theta) = qProbe
  const isoPredPolylines = useMemo<PolylineLayer[]>(() => {
    const level = extractContours(baseData.predGrid, [qProbe])[0];
    if (!level) return [];
    return chainContourSegments(level.segments).map((pts) => ({
      points: pts,
      color: '#4f46e5',
      width: 2.1,
    }));
  }, [baseData.predGrid, qProbe]);

  const isProgressive = isAnimating || !hasCompletedSweep;
  const pathPoints = (
    isProgressive
      ? baseData.predProfile.optimalThetas.slice(0, safeQIdx + 1)
      : baseData.predProfile.optimalThetas
  ).filter((_, idx) => Number.isFinite(baseData.predProfile.deltaCost[idx]));

  const fullPathChunks = splitJumpPath(
    baseData.predProfile.optimalThetas.filter((_, idx) =>
      Number.isFinite(baseData.predProfile.deltaCost[idx]),
    ),
    baseData.maxJump,
  );
  const tracedPathChunks = splitJumpPath(pathPoints, baseData.maxJump);

  const paramPolylines: PolylineLayer[] = [
    ...(isProgressive
      ? fullPathChunks.map((pts) => ({
          points: pts,
          color: '#0f766e',
          width: 1.4,
          opacity: 0.25,
        }))
      : []),
    ...tracedPathChunks.map((pts) => ({
      points: pts,
      color: '#0f766e',
      width: 2.4,
    })),
    ...isoPredPolylines,
  ];

  const qGridDomain: readonly [number, number] = [
    baseData.predProfile.qGrid[0]!,
    baseData.predProfile.qGrid[nQ - 1]!,
  ];
  const pLo = baseData.predProfile.ciLower;
  const pHi = baseData.predProfile.ciUpper;
  const ciSpan =
    pLo !== null || pHi !== null
      ? {
          start: pLo ?? qGridDomain[0],
          end: pHi ?? qGridDomain[1],
          color: '#0f766e',
        }
      : null;

  const sweptQ = isProgressive
    ? baseData.predProfile.qGrid.slice(0, safeQIdx + 1)
    : baseData.predProfile.qGrid;
  const sweptDeltaL = isProgressive
    ? baseData.predProfile.deltaCost.slice(0, safeQIdx + 1)
    : baseData.predProfile.deltaCost;

  const deltaLo = baseData.starDelta.confLower[0]!;
  const deltaHi = baseData.starDelta.confUpper[0]!;
  const exactIntervalMarker =
    pLo !== null || pHi !== null
      ? [
          {
            x: clampedTStar,
            lower: pLo ?? qGridDomain[0],
            upper: pHi ?? qGridDomain[1],
            color: '#0f766e',
            width: 3.2,
          },
        ]
      : [];

  const activeStep = STEP_META[step];
  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';

  const marginalCurves = useMemo<MarginalCurvesConfig>(
    () => ({
      curvesX: [
        {
          id: 'profile',
          points: buildProfileMarginal(baseData.paramProf0),
          color: '#0f766e',
          width: 1.75,
          fillOpacity: 0.12,
        },
        {
          id: 'fim',
          points: buildGaussianMarginal(
            baseData.opt.theta[0],
            baseData.fim.marginalStd[0],
            bounds[0],
          ),
          color: '#db2777',
          width: 1.5,
          dashArray: '5 3',
        },
      ],
      curvesY: [
        {
          id: 'profile',
          points: buildProfileMarginal(baseData.paramProf1),
          color: '#0f766e',
          width: 1.75,
          fillOpacity: 0.12,
        },
        {
          id: 'fim',
          points: buildGaussianMarginal(
            baseData.opt.theta[1],
            baseData.fim.marginalStd[1],
            bounds[1],
          ),
          color: '#db2777',
          width: 1.5,
          dashArray: '5 3',
        },
      ],
      title: 'Rel. Profile',
      subtitle: 'exp(−ΔL)',
    }),
    [baseData.paramProf0, baseData.paramProf1, baseData.opt.theta, baseData.fim.marginalStd, bounds],
  );

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top row: Guided Derivation + Metrics (left) & Input-Output CI Comparison (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <h2>2B · Prediction Profile Likelihood</h2>

              <div className="m1-controls-bar is-stacked">
                <div className="chip-group" role="group" aria-label="Prediction profile steps">
                  {(
                    [
                      [1, '1. Why Not Delta?'],
                      [2, '2. Constrained Sweep'],
                      [3, '3. Exact vs. Delta'],
                      [4, '4. Sharp Predictions'],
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
                    onClick={() => setStep((s) => (s === 4 ? 1 : ((s + 1) as PredProfileStep)))}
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
                    title="Animate sweeping candidate prediction q across its reachable range"
                  >
                    {isAnimating ? '⏸ Pause Sweep' : '▶ Sweep q'}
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
                  <span className="metric-label">
                    Candidate <MathFormula tex="q" />
                  </span>
                  <span className="metric-value">{qProbe.toFixed(3)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Profile <MathFormula tex="\Delta L_{\mathrm{PPL}}" />
                  </span>
                  <span className="metric-value">
                    {Number.isFinite(qDeltaL) ? qDeltaL.toFixed(2) : '∞'}
                  </span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">
                    Exact {Math.round(confidence * 100)}% CI
                  </span>
                  <span className="metric-value">
                    [{formatVal(pLo)}, {formatVal(pHi)}]
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    1B Delta {Math.round(confidence * 100)}% CI
                  </span>
                  <span className="metric-value">
                    [{deltaLo.toFixed(3)}, {deltaHi.toFixed(3)}]
                  </span>
                </div>
              </div>
            </div>

            {/* Top-Right: Input-Output comparison of exact PPL bar vs symmetric Delta band */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Input–Output Space: Exact Profile CI vs. 1B Delta Band at{' '}
                  <MathFormula tex="t^*" />
                </span>
              </div>
              <p className="viz-card-desc">
                The capped teal bar at <MathFormula tex="t^*" /> shows the exact nonlinear CI inside
                the symmetric pink Delta band; the indigo dot tracks candidate{' '}
                <MathFormula tex="q" />.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={model.inputDomain}
                  yDomain={baseData.ioYDomain}
                  height={220}
                  bands={[
                    {
                      t: baseData.deltaBand.tEval,
                      lower: baseData.deltaBand.confLower,
                      upper: baseData.deltaBand.confUpper,
                      color: '#db2777',
                      opacity: 0.24,
                    },
                  ]}
                  curves={[
                    {
                      t: baseData.deltaBand.tEval,
                      y: baseData.deltaBand.mean,
                      color: '#0f766e',
                      width: 2.1,
                    },
                  ]}
                  verticalLine={{
                    x: clampedTStar,
                    color: '#4f46e5',
                    label: `t*=${clampedTStar.toFixed(2)}`,
                  }}
                  intervalMarkers={exactIntervalMarker}
                  points={[
                    { t: obsT, y: obsData, sigma, color: '#c2410c', radius: 3.6 },
                    { t: [clampedTStar], y: [qProbe], color: '#4f46e5', radius: 4.8, opacity: 1 },
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f766e" />
                  Exact PPL CI
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#db2777' }} />
                  1B Delta band
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#4f46e5' }} />
                  Probe <MathFormula tex="q" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#c2410c' }} />
                  Data
                </span>
              </div>
            </figure>
          </div>

          {/* Bottom row: Parameter Space Iso-Prediction Contour (left) & 1-D PPL Curve (right) */}
          <div className="ws-grid-2 m1-bottom-row is-tall">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Parameter Space: Iso-Prediction Curve{' '}
                  <MathFormula tex="f(t^*;\boldsymbol{\theta}) = q" />
                </span>
              </div>
              <p className="viz-card-desc">
                Solid indigo shows <MathFormula tex="f(t^*;\boldsymbol{\theta}) = q" />; top &amp;
                right strips show parameter relative profiles{' '}
                <MathFormula tex={String.raw`e^{-\Delta L_{\mathrm{PL}}}`} /> alongside the teal
                optimal path.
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
                  highlightPoint={Number.isFinite(qDeltaL) ? qOptTheta : null}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#4f46e5" />
                  Iso-pred. <MathFormula tex="f=q" />
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#4f46e5' }} />
                  Constrained min
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f766e" />
                  Profile path
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#db2777" />
                  1A FIM
                </span>
              </div>
            </figure>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  1-D Prediction Profile <MathFormula tex="\Delta L_{\mathrm{PPL}}(q)" /> vs. 1B
                  Delta Parabola
                </span>
              </div>
              <p className="viz-card-desc">
                Exact teal profile captures nonlinear walls &amp; skewness; crossings with the amber
                Wilks line give the {Math.round(confidence * 100)}% prediction CI.
              </p>
              <div className="viz-plot-host">
                <LineChartPlot
                  height={374}
                  xDomain={qGridDomain}
                  yDomain={[0, baseData.yMax]}
                  xLabel={`Prediction q = f(t* = ${clampedTStar.toFixed(2)}; θ)`}
                  yLabel="ΔL_PPL"
                  xSpan={ciSpan}
                  hLines={[
                    {
                      y: baseData.predProfile.thresholdDeltaCost,
                      color: '#d97706',
                      dashed: true,
                      label: `${Math.round(confidence * 100)}% Wilks = ${baseData.predProfile.thresholdDeltaCost.toFixed(2)}`,
                    },
                  ]}
                  vLines={[
                    {
                      x: qProbe,
                      color: '#4f46e5',
                      dashed: true,
                      label: `q=${qProbe.toFixed(2)}`,
                    },
                  ]}
                  lines={[
                    {
                      x: baseData.predProfile.qGrid,
                      y: baseData.deltaParabola,
                      color: '#db2777',
                      width: 1.85,
                      dashed: true,
                    },
                    ...(isProgressive
                      ? [
                          {
                            x: baseData.predProfile.qGrid,
                            y: baseData.predProfile.deltaCost,
                            color: '#0f766e',
                            width: 1.4,
                            opacity: 0.22,
                          },
                        ]
                      : []),
                    {
                      x: sweptQ,
                      y: sweptDeltaL,
                      color: '#0f766e',
                      width: 2.5,
                    },
                  ]}
                  scatters={
                    Number.isFinite(qDeltaL)
                      ? [
                          {
                            x: [qProbe],
                            y: [Math.min(baseData.yMax, qDeltaL)],
                            color: '#4f46e5',
                            radius: 5.2,
                            opacity: 1,
                          },
                        ]
                      : []
                  }
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f766e" />
                  Profile <MathFormula tex="\Delta L_{\mathrm{PPL}}" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#db2777" />
                  1B Delta parabola
                </span>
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
              setIsAnimating(false);
              setHasCompletedSweep(true);
            }}
            selectId="m2-ppl-model"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>Prediction Profile Controls</span>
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
                Query <MathFormula tex="t^*" />
              </span>
              <input
                type="range"
                min={domLo}
                max={domHi}
                step={0.05}
                value={clampedTStar}
                onChange={(e) => setTStar(Number(e.target.value))}
              />
              <span className="slider-val">{clampedTStar.toFixed(2)}</span>
            </label>

            <div className="chip-group" role="group" aria-label="Query presets">
              <button
                type="button"
                className="chip-btn"
                onClick={() => setTStar(obsT[1]!)}
              >
                Anchor <MathFormula tex="t_2" />
              </button>
              <button
                type="button"
                className="chip-btn"
                onClick={() => setTStar(0.5 * (obsT[1]! + obsT[2]!))}
              >
                Interp.
              </button>
              <button
                type="button"
                className="chip-btn"
                onClick={() => setTStar(domHi - 0.05 * (domHi - domLo))}
              >
                Extrap.
              </button>
            </div>

            <label className="slider-row">
              <span>
                Probe <MathFormula tex="q" />
              </span>
              <input
                type="range"
                min={0}
                max={nQ - 1}
                step={1}
                value={safeQIdx}
                onChange={(e) => {
                  setIsAnimating(false);
                  setHasCompletedSweep(true);
                  setQIdx(Number(e.target.value));
                }}
              />
              <span className="slider-val">{qProbe.toFixed(2)}</span>
            </label>
          </div>
        </aside>
      </div>
    </section>
  );
}
