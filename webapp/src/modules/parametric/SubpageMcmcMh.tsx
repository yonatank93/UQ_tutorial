import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { LegendSwatch } from '../../components/common/LegendSwatch';
import { MathFormula } from '../../components/common/MathFormula';
import { ModelSelectorSidebar } from '../../components/common/ModelSelector';
import { easeInOutCubic, lerpPt, useRafLoop } from '../../components/common/useRafLoop';
import { CostLandscapePlot } from '../../components/views/CostLandscapePlot';
import type {
  ArrowLayer,
  DraggableMarkerConfig,
  MarginalHistogramConfig,
  PolylineLayer,
  RingMarker,
  ScatterLayer,
} from '../../components/views/CostLandscapePlot';
import { LineChartPlot } from '../../components/views/LineChartPlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  computeDeltaMethodBand,
  computeFimEllipse,
  computeLaplaceApproximation,
  createMcmcStream,
  extractContours,
  fimDeltaCostThreshold,
  findBestFit,
  predict,
  samplePosteriorCostGrid,
} from '../../math';
import type { McmcStream } from '../../math';
import {
  PriorControls,
  SidebarLockBadge,
  buildPriorCircle,
  clampPriorMean,
  defaultPriorMeanForModel,
} from './PriorControls';
import type { ParametricSharedProps } from './SubpageFimCurvature';

type MhStep = 1 | 2 | 3 | 4;
type DiagTab = 'trace' | 'acf';

const INITIAL_WARMUP_STEPS = 120;
const BATCH_ADD_STEPS = 250;

const STEP_META: Readonly<Record<MhStep, { readonly tex: string; readonly copy: ReactNode }>> = {
  1: {
    tex: String.raw`p(\boldsymbol{\theta}\mid\mathbf{y}) \propto \exp\!\big(-U(\boldsymbol{\theta})\big), \qquad U(\boldsymbol{\theta}) = L(\boldsymbol{\theta}) + \tfrac{1}{2\sigma_0^2}\|\boldsymbol{\theta}-\boldsymbol{\mu}_0\|^2`,
    copy: (
      <>
        <strong>Beyond 1C Laplace:</strong> Laplace approximates the posterior as a single Gaussian
        ellipse around <MathFormula tex="\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}" />.{' '}
        <strong>MCMC</strong> instead draws exact samples from{' '}
        <MathFormula tex="p(\boldsymbol{\theta}\mid\mathbf{y}) \propto e^{-U(\boldsymbol{\theta})}" />:
        because it only compares <em>ratios</em> <MathFormula tex="e^{-\Delta U}" /> between two
        points, the intractable normalizing integral cancels out. <em>(Below, watch the marginal
        histograms converge to the true non-Gaussian posterior.)</em>
      </>
    ),
  },
  2: {
    tex: String.raw`\boldsymbol{\theta}' \sim \mathcal{N}(\boldsymbol{\theta}^{(t)},\, \sigma_{\mathrm{prop}}^2 I), \qquad \alpha = \min\!\big(1,\, e^{-(U(\boldsymbol{\theta}')-U(\boldsymbol{\theta}^{(t)}))}\big)`,
    copy: (
      <>
        <strong>How Propose &amp; Accept Works:</strong> From the current state{' '}
        <MathFormula tex="\boldsymbol{\theta}^{(t)}" />, propose a random candidate{' '}
        <MathFormula tex="\boldsymbol{\theta}'" /> within step scale{' '}
        <MathFormula tex="\sigma_{\mathrm{prop}}" /> and accept with probability{' '}
        <MathFormula tex="\alpha" />. More probable moves (<MathFormula tex="\Delta U \le 0" />)
        always accept; uphill moves (<MathFormula tex="\Delta U > 0" />) accept probabilistically
        so the chain still explores the tails. Rejected moves stay at{' '}
        <MathFormula tex="\boldsymbol{\theta}^{(t)}" /> and count it again.{' '}
        <em>(Use ▶ Animate or Next → to watch green accepts and rose rejects.)</em>
      </>
    ),
  },
  3: {
    tex: String.raw`\text{Small } \sigma_{\mathrm{prop}} \Rightarrow \text{high } \alpha,\; \text{slow crawl}; \qquad \text{Large } \sigma_{\mathrm{prop}} \Rightarrow \text{wall hits, low } \alpha`,
    copy: (
      <>
        <strong>The Step-Size Dilemma:</strong> Isotropic proposals face an unavoidable trade-off
        between acceptance rate and exploration speed. If <MathFormula tex="\sigma_{\mathrm{prop}}" />{' '}
        is <strong>too small</strong>, nearly every step accepts yet consecutive draws barely move,
        causing sluggish diffusion (<MathFormula tex="\tau_{\mathrm{int}} \gg 1" />). If{' '}
        <MathFormula tex="\sigma_{\mathrm{prop}}" /> is <strong>too large</strong>, candidates land
        outside narrow canyon walls and repeatedly reject, freezing the chain in place.{' '}
        <em>(Test Small / Tuned / Large in the sidebar to observe both extremes.)</em>
      </>
    ),
  },
  4: {
    tex: String.raw`\text{ESS} = \frac{N_{\mathrm{post}}}{\tau_{\mathrm{int}}}, \qquad \hat{R}^p = \frac{n-1}{n} + \frac{m+1}{m}\,\lambda_{\max}\!\big(W^{-1}B\big) < 1.1`,
    copy: (
      <>
        <strong>Verifying Convergence:</strong> Sequential MCMC draws are correlated, never i.i.d.
        First discard the transient <strong>MSER burn-in</strong> where walkers forget their start;
        next measure serial correlation decay <MathFormula tex="c(\tau)" /> to estimate{' '}
        <strong>Effective Sample Size (ESS)</strong>; finally check the Brooks–Gelman multivariate
        potential scale reduction factor <MathFormula tex="\hat{R}^p" />, which compares
        between-chain covariance <MathFormula tex="B" /> against within-chain covariance{' '}
        <MathFormula tex="W" /> along the worst direction (<MathFormula tex="\hat{R}^p \to 1" />{' '}
        once independent chains mix over the same posterior).
      </>
    ),
  },
};

const WALKER_COLORS = ['#0f766e', '#2563eb', '#d97706', '#7c3aed'] as const;

function buildCirclePolyline(
  center: readonly [number, number],
  radius: number,
  nPoints = 48,
): (readonly [number, number])[] {
  const pts: (readonly [number, number])[] = [];
  for (let i = 0; i <= nPoints; i += 1) {
    const phi = (2 * Math.PI * i) / nPoints;
    pts.push([center[0] + radius * Math.cos(phi), center[1] + radius * Math.sin(phi)]);
  }
  return pts;
}

/** Map speed slider (0.5..15) smoothly to steps/sec: gentle at 0.5–2×, brisk up to ~110 steps/sec at 15× */
function speedToRate(speed: number): number {
  return speed <= 2 ? 1.1 * speed : 2.2 + Math.pow(speed - 2, 1.75) * 1.1;
}

export function SubpageMcmcMh({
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
  const [step, setStep] = useState<MhStep>(1);
  const [diagTab, setDiagTab] = useState<DiagTab>('trace');
  const [stepScale, setStepScale] = useState(0.16);
  const [priorStd, setPriorStd] = useState(1.5);
  const [priorMu0, setPriorMu0] = useState(
    () => defaultPriorMeanForModel(baseModel.id, paramMode, bounds)[0],
  );
  const [priorMu1, setPriorMu1] = useState(
    () => defaultPriorMeanForModel(baseModel.id, paramMode, bounds)[1],
  );
  const [seed, setSeed] = useState(17);

  // Unlimited live streaming animation state
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1.0);
  const [phase, setPhase] = useState(0.85);
  const [streamVersion, setStreamVersion] = useState(0);
  const [diagVersion, setDiagVersion] = useState(0);

  // Reset prior center cleanly whenever model or parameterization scale switches
  useEffect(() => {
    const [d0, d1] = defaultPriorMeanForModel(baseModel.id, paramMode, bounds);
    setPriorMu0(d0);
    setPriorMu1(d1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseModel.id, paramMode]);

  const [clampedMu0, clampedMu1] = clampPriorMean([priorMu0, priorMu1], bounds);
  const isLocked = isPlaying;

  const obsT = model.defaultObservationPoints;
  const obsData = model.defaultData;
  const sigma = useMemo(() => model.defaultSigma.map((s) => s * sigmaScale), [model, sigmaScale]);

  // Static landscape + 1C Laplace reference
  const landscape = useMemo(() => {
    const priorMean: [number, number] = [clampedMu0, clampedMu1];

    const mle = findBestFit(model, obsT, obsData, sigma, bounds);
    const lap = computeLaplaceApproximation(
      model,
      obsT,
      obsData,
      sigma,
      bounds,
      priorMean,
      priorStd,
      mle.theta,
    );
    const postGrid = samplePosteriorCostGrid(
      model,
      bounds,
      obsT,
      obsData,
      sigma,
      priorMean,
      priorStd,
      58,
    );
    const contours = extractContours(postGrid, buildDefaultContourLevels(postGrid, 7));
    const dc = fimDeltaCostThreshold(confidence, 2);
    const lapEllipse = computeFimEllipse(lap.thetaMap, lap.posteriorPrecision, dc, 120);
    const priorCircle = buildPriorCircle(priorMean, priorStd, 84);

    const [domLo, domHi] = baseModel.inputDomain;
    const tGrid = Array.from({ length: 84 }, (_, i) => domLo + ((domHi - domLo) * i) / 83);
    const avgSig = sigma.reduce((a, v) => a + v, 0) / Math.max(sigma.length, 1);
    const lapBand = computeDeltaMethodBand(
      model,
      lap.thetaMap,
      lap.posteriorCov,
      tGrid,
      avgSig,
      confidence,
    );

    return { mle, priorMean, priorCircle, lap, postGrid, contours, lapEllipse, tGrid, lapBand };
  }, [baseModel, model, bounds, obsT, obsData, sigma, clampedMu0, clampedMu1, priorStd, confidence]);

  const handleDragPriorMean = useCallback((nextPt: readonly [number, number]) => {
    setPriorMu0(Number(nextPt[0].toFixed(2)));
    setPriorMu1(Number(nextPt[1].toFixed(2)));
  }, []);

  const draggablePriorMarker = useMemo<DraggableMarkerConfig>(
    () => ({
      pt: [clampedMu0, clampedMu1],
      color: '#356ba3',
      shape: 'triangle',
      allowCanvasDrag: true,
      disabled: isLocked,
      ariaLabel: 'Drag to move Gaussian prior mean μ₀',
      onChange: handleDragPriorMean,
    }),
    [clampedMu0, clampedMu1, isLocked, handleDragPriorMean],
  );

  // Build fresh stateful MH stream whenever model/config changes, pre-warmed to INITIAL_WARMUP_STEPS
  const streamConfig = useMemo(
    () => ({
      model,
      observationPoints: obsT,
      data: obsData,
      sigma,
      bounds,
      startCenter: landscape.lap.thetaMap,
      priorMean: landscape.priorMean,
      priorStd,
      temperature: 1.0,
      sampler: 'mh' as const,
      nWalkers: 6,
      stepScale,
      seed,
    }),
    [model, obsT, obsData, sigma, bounds, landscape.lap.thetaMap, landscape.priorMean, priorStd, stepScale, seed],
  );

  const streamRef = useRef<McmcStream | null>(null);
  const configKeyRef = useRef<object | null>(null);
  const phaseRef = useRef(0.85);
  const singleStepRef = useRef(false);
  const lastDiagTimeRef = useRef(0);

  // Synchronous SSR-safe initialization & reset on config change
  if (configKeyRef.current !== streamConfig || streamRef.current === null) {
    const s = createMcmcStream(streamConfig);
    s.advance(INITIAL_WARMUP_STEPS);
    streamRef.current = s;
    configKeyRef.current = streamConfig;
    phaseRef.current = 0.85;
  }

  useEffect(() => {
    singleStepRef.current = false;
    setIsPlaying(false);
    setPhase(0.85);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
  }, [streamConfig]);

  // Smooth 60 FPS unlimited streaming loop (also drives smooth single-step "Next →" animation)
  useRafLoop(isPlaying, (dt) => {
    const stream = streamRef.current;
    if (!stream) return;

    if (singleStepRef.current) {
      const stepRate = 1.15 * Math.min(Math.max(speed, 0.5), 1.5);
      const nextPhase = phaseRef.current + dt * stepRate;
      if (nextPhase >= 0.94) {
        phaseRef.current = 0.94;
        setPhase(0.94);
        singleStepRef.current = false;
        setIsPlaying(false);
        return;
      }
      phaseRef.current = nextPhase;
      setPhase(nextPhase);
      return;
    }

    const rate = speedToRate(speed);
    const nextPhaseTotal = phaseRef.current + dt * rate;
    const wholeSteps = Math.min(18, Math.floor(nextPhaseTotal));
    const frac = nextPhaseTotal - Math.floor(nextPhaseTotal);

    if (wholeSteps > 0) {
      stream.advance(wholeSteps);
      setStreamVersion((v) => v + 1);
      const now = performance.now();
      if (speed <= 2 || now - lastDiagTimeRef.current >= 160) {
        lastDiagTimeRef.current = now;
        setDiagVersion((v) => v + 1);
      }
    }
    phaseRef.current = frac;
    setPhase(frac);
  });

  const handleTogglePlay = () => {
    if (isPlaying && !singleStepRef.current) {
      setIsPlaying(false);
      return;
    }
    singleStepRef.current = false;
    setIsPlaying(true);
  };

  const handleStepOnce = () => {
    streamRef.current?.advance(1);
    singleStepRef.current = true;
    phaseRef.current = 0;
    setPhase(0);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
    setIsPlaying(true);
  };

  const handleAddBatch = () => {
    singleStepRef.current = false;
    streamRef.current?.advance(BATCH_ADD_STEPS);
    phaseRef.current = 0.85;
    setPhase(0.85);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
  };

  const handleResetToZero = () => {
    singleStepRef.current = false;
    setIsPlaying(false);
    const fresh = createMcmcStream(streamConfig);
    streamRef.current = fresh;
    phaseRef.current = 0.999;
    setPhase(0);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
  };

  const stream = streamRef.current!;

  // Live diagnostics & prediction band (refreshed at diagVersion ticks)
  const diagSnapshot = useMemo(() => {
    void diagVersion;
    const diag = stream.getDiagnostics();
    const trace = stream.getTracePlotData(0, 4, 260);
    const postBand = stream.getPredictionBand(landscape.tGrid, confidence);
    const lagAxis = Array.from({ length: diag.acfCurve0.length }, (_, i) => i);

    let yLo = Infinity;
    let yHi = -Infinity;
    const consider = (v: number) => {
      if (Number.isFinite(v)) {
        if (v < yLo) yLo = v;
        if (v > yHi) yHi = v;
      }
    };
    obsData.forEach(consider);
    postBand.lower.forEach(consider);
    postBand.upper.forEach(consider);
    landscape.lapBand.confLower.forEach(consider);
    landscape.lapBand.confUpper.forEach(consider);
    const pad = Math.max(0.1 * (yHi - yLo), 0.06);
    const ioYDomain: readonly [number, number] = [yLo - pad, yHi + pad];

    return { diag, trace, postBand, lagAxis, ioYDomain };
  }, [diagVersion, stream, landscape.tGrid, landscape.lapBand, obsData, confidence]);

  // Live scatter, marginals, chain trail, and current move (refreshed at streamVersion ticks)
  const liveVisual = useMemo(() => {
    void streamVersion;
    return {
      stepCount: stream.getStepCount(),
      totalDraws: stream.getTotalDraws(),
      hists: stream.getHistograms(),
      cloud: stream.getCloud(),
      trail: stream.getWalker0Trail(),
      rejects: stream.getRecentRejects(),
      activeMove: stream.getLastMhMove(),
    };
  }, [streamVersion, stream]);

  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';
  const p0Tex = model.parameters[0]?.latex ?? '\\theta_1';
  const { diag, trace, postBand, lagAxis, ioYDomain } = diagSnapshot;
  const activeMove = liveVisual.activeMove;
  const converged =
    Number.isFinite(diag.rhatMulti) &&
    diag.rhatMulti < 1.1 &&
    Math.max(...diag.splitRhat) < 1.1;

  // Fluid Chi-Feng phase motion: [0, 0.38) propose -> [0.38, 0.84) glide/fade -> [0.84, 1) settle
  const isFastMode = isPlaying && !singleStepRef.current && speed >= 5;
  const effPhase = isFastMode ? 0.78 : phase;
  const isProposing = effPhase < 0.38;
  const propProg = easeInOutCubic(Math.min(1, effPhase / 0.38));
  const decProg = easeInOutCubic(Math.max(0, Math.min(1, (effPhase - 0.38) / 0.46)));

  const currentWalkerPos: readonly [number, number] = activeMove
    ? activeMove.accepted && !isProposing
      ? lerpPt(activeMove.from, activeMove.proposed, decProg)
      : activeMove.from
    : landscape.lap.thetaMap;

  const proposalTip: readonly [number, number] | null = activeMove
    ? isProposing
      ? lerpPt(activeMove.from, activeMove.proposed, propProg)
      : activeMove.proposed
    : null;

  const proposalOpacity = !activeMove
    ? 0
    : isProposing
      ? 0.92
      : activeMove.accepted
        ? Math.max(0.22, 1 - decProg * 0.68)
        : Math.max(0, 1 - decProg * 0.92);

  const scatterLayers: ScatterLayer[] = [
    {
      points: liveVisual.cloud,
      color: '#0f766e',
      radius: 2.25,
      opacity: 0.46,
    },
  ];

  const polylines: PolylineLayer[] = [
    { points: landscape.priorCircle, color: '#356ba3', width: 1.45, dashArray: '2 3', opacity: 0.8 },
  ];
  if (landscape.lapEllipse.length > 0) {
    polylines.push({ points: landscape.lapEllipse, color: '#db2777', width: 1.95, dashed: true });
  }
  if (liveVisual.trail.length > 1) {
    const tail = [...liveVisual.trail.slice(-36), currentWalkerPos];
    polylines.push({ points: tail, color: '#4f46e5', width: 1.45, opacity: 0.48 });
  }
  liveVisual.rejects.forEach((rej, ri) => {
    polylines.push({
      points: [rej.from, rej.to],
      color: '#e11d48',
      width: 1.35,
      dashArray: '3 3',
      opacity: ri === 0 ? 0.28 : 0.14,
    });
  });
  if (activeMove) {
    const circleRadius = 2 * stepScale * (isProposing ? 0.25 + 0.75 * propProg : 1.0);
    polylines.push({
      points: buildCirclePolyline(activeMove.from, circleRadius),
      color: '#334155',
      width: 1.35,
      dashArray: '4 3',
      opacity: isProposing ? 0.85 : Math.max(0.24, 0.85 * (1 - decProg * 0.62)),
    });
  }

  const arrows: ArrowLayer[] =
    activeMove && proposalTip && proposalOpacity > 0.03
      ? [
          {
            from: activeMove.from,
            to: proposalTip,
            color: isProposing ? '#334155' : activeMove.accepted ? '#059669' : '#e11d48',
            width: 2.2,
            opacity: proposalOpacity,
            head: true,
          },
        ]
      : [];

  const secondaryMarkers =
    activeMove && proposalTip && proposalOpacity > 0.04
      ? [
          {
            pt: proposalTip,
            color: isProposing ? '#334155' : activeMove.accepted ? '#059669' : '#e11d48',
            shape:
              isProposing || activeMove.accepted ? ('circle' as const) : ('triangle' as const),
            opacity: proposalOpacity,
          },
        ]
      : [];

  const ringMarkers: RingMarker[] = [];
  if (activeMove && !isProposing && effPhase < 0.88 && !isFastMode) {
    ringMarkers.push({
      pt: activeMove.proposed,
      radiusPx: 6 + decProg * (activeMove.accepted ? 15 : 10),
      color: activeMove.accepted ? '#059669' : '#e11d48',
      opacity: Math.max(0, 0.85 * (1 - decProg)),
      width: 1.8,
      dashed: !activeMove.accepted,
    });
  }

  const marginals: MarginalHistogramConfig = {
    binsX: liveVisual.hists.binsX,
    binsY: liveVisual.hists.binsY,
    refGaussianX: [landscape.lap.thetaMap[0], landscape.lap.marginalStd[0]],
    refGaussianY: [landscape.lap.thetaMap[1], landscape.lap.marginalStd[1]],
    color: '#0f766e',
    refColor: '#db2777',
  };

  const activeWalkerCurve = useMemo(
    () => predict(model, currentWalkerPos, landscape.tGrid),
    [currentWalkerPos, model, landscape.tGrid],
  );

  const activeStep = STEP_META[step];

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top Row: Guided Derivation + Live Metrics (left) & Live Trace / ACF (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <h2>4A · Metropolis–Hastings (Random-Walk MCMC) &amp; Diagnostics</h2>

              <div className="m1-controls-bar is-stacked">
                <div className="chip-group" role="group" aria-label="MH derivation steps">
                  {(
                    [
                      [1, '1. Bayes & MCMC'],
                      [2, '2. Propose & Accept'],
                      [3, '3. Step-Size Dilemma'],
                      [4, '4. Diagnostics'],
                    ] as const
                  ).map(([s, label]) => (
                    <button
                      key={s}
                      type="button"
                      className={step === s ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => {
                        setStep(s);
                        if (s === 4) setDiagTab('acf');
                      }}
                    >
                      {label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => setStep((s) => (s === 4 ? 1 : ((s + 1) as MhStep)))}
                    title="Advance derivation step"
                  >
                    Step →
                  </button>
                </div>

                <div className="chip-group" role="group" aria-label="MH live streaming controls">
                  <button
                    type="button"
                    className={
                      isPlaying && !singleStepRef.current
                        ? 'chip-btn is-accent is-fixed-play'
                        : 'chip-btn is-fixed-play'
                    }
                    onClick={handleTogglePlay}
                    title="Stream unlimited MH samples live"
                  >
                    {isPlaying && !singleStepRef.current ? '⏸ Pause' : '▶ Animate'}
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={handleStepOnce}
                    title="Animate 1 exact MH step"
                  >
                    Next →
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={handleAddBatch}
                    title={`Instantly draw +${BATCH_ADD_STEPS} steps across all walkers without animation`}
                  >
                    +{BATCH_ADD_STEPS} Steps
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={handleResetToZero}
                    title="Clear all samples back to step 0"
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
                  <span className="metric-label">Steps / Draws</span>
                  <span className="metric-value">
                    {liveVisual.stepCount} / {liveVisual.totalDraws}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">Accept Rate</span>
                  <span className="metric-value">
                    {Number.isFinite(diag.acceptanceRate)
                      ? `${(diag.acceptanceRate * 100).toFixed(0)}%`
                      : '—'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Max <MathFormula tex="\tau_{\mathrm{int}}" />
                  </span>
                  <span className="metric-value">
                    {Number.isFinite(diag.autocorrTime[0])
                      ? Math.max(...diag.autocorrTime).toFixed(1)
                      : '—'}
                  </span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">Min ESS</span>
                  <span className="metric-value">
                    {Number.isFinite(diag.ess[0]) ? Math.min(...diag.ess).toFixed(0) : '—'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Multivar. <MathFormula tex="\hat{R}^p" />
                  </span>
                  <span className="metric-value">
                    {Number.isFinite(diag.rhatMulti) ? diag.rhatMulti.toFixed(2) : '—'}
                  </span>
                </div>
              </div>
            </div>

            {/* Top-Right: Live-Growing Trace & MSER Burn-in / Autocorrelation Function */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  {diagTab === 'trace' ? (
                    <>
                      Live Trace (<MathFormula tex={p0Tex} />) · {liveVisual.stepCount} steps
                    </>
                  ) : (
                    <>
                      Live Autocorrelation <MathFormula tex="c(\tau)" /> (
                      <MathFormula tex={p0Tex} />)
                    </>
                  )}
                </span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <div className="chip-group" role="group" aria-label="Diagnostic plot switcher">
                    <button
                      type="button"
                      className={diagTab === 'trace' ? 'chip-btn is-accent' : 'chip-btn'}
                      style={{ padding: '1px 7px', fontSize: 10.5 }}
                      onClick={() => setDiagTab('trace')}
                    >
                      Trace
                    </button>
                    <button
                      type="button"
                      className={diagTab === 'acf' ? 'chip-btn is-accent' : 'chip-btn'}
                      style={{ padding: '1px 7px', fontSize: 10.5 }}
                      onClick={() => setDiagTab('acf')}
                    >
                      ACF
                    </button>
                  </div>
                  <span className={`status-pill ${converged ? 'is-ok' : 'is-warn'}`}>
                    {!Number.isFinite(diag.rhatMulti)
                      ? 'Warming…'
                      : converged
                        ? 'R̂ᵖ < 1.1'
                        : `R̂ᵖ = ${diag.rhatMulti.toFixed(2)}`}
                  </span>
                </div>
              </div>
              <p className="viz-card-desc">
                {diagTab === 'trace'
                  ? 'Updates live as new samples arrive; shaded rose marks MSER burn-in discarded before ESS & R̂ᵖ.'
                  : 'Updates live as the chain grows; slow decay slashes Effective Sample Size (ESS = N / τ_int).'}
              </p>
              <div className="viz-plot-host">
                {diagTab === 'trace' ? (
                  <LineChartPlot
                    height={220}
                    xLabel="MCMC Step t"
                    yLabel={p0Sym}
                    xDomain={[0, Math.max(20, liveVisual.stepCount)]}
                    xSpan={
                      diag.burnin > 0
                        ? { start: 0, end: diag.burnin, color: '#e11d48' }
                        : null
                    }
                    vLines={
                      diag.burnin > 0
                        ? [
                            {
                              x: diag.burnin,
                              color: '#e11d48',
                              dashed: true,
                              label: `Burn-in ${diag.burnin}`,
                            },
                          ]
                        : undefined
                    }
                    lines={trace.series.map((ys, idx) => ({
                      x: trace.x,
                      y: ys,
                      color: WALKER_COLORS[idx % WALKER_COLORS.length]!,
                      width: idx === 0 ? 1.55 : 1.0,
                      opacity: idx === 0 ? 0.92 : 0.45,
                    }))}
                  />
                ) : (
                  <LineChartPlot
                    height={220}
                    xLabel="Lag τ (steps)"
                    yLabel="ACF c(τ)"
                    yDomain={[-0.25, 1.05]}
                    hLines={[
                      { y: 0, color: '#64748b', dashed: true },
                      ...(Number.isFinite(diag.autocorrTime[0])
                        ? [
                            {
                              y: 0.1,
                              color: '#0f766e',
                              dashed: true,
                              label: `τ_int = ${diag.autocorrTime[0].toFixed(1)}`,
                            },
                          ]
                        : []),
                    ]}
                    lines={[
                      {
                        x: lagAxis,
                        y: diag.acfCurve0,
                        color: '#0f766e',
                        width: 2.2,
                      },
                    ]}
                  />
                )}
              </div>
              <div className="viz-legend">
                {diagTab === 'trace' ? (
                  <>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="solid" color="#0f766e" />
                      Walker 1 (animated)
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="solid" color="#2563eb" />
                      Other walkers
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="dashed" color="#e11d48" />
                      MSER burn-in
                    </span>
                  </>
                ) : (
                  <>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="solid" color="#0f766e" />
                      MH ACF <MathFormula tex="c(\tau)" />
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="dashed" color="#0f766e" />
                      0.1 decorrelation ref.
                    </span>
                  </>
                )}
              </div>
            </figure>
          </div>

          {/* Bottom Row: Parameter Space + Top/Right Marginals (left) & Prediction Band (right) */}
          <div className="ws-grid-2 m1-bottom-row is-tall">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Posterior Surface <MathFormula tex="U(\boldsymbol{\theta})" /> &amp; Live
                  Marginals ({liveVisual.totalDraws} draws)
                </span>
                {activeMove ? (
                  <span
                    className={`status-pill ${
                      isProposing
                        ? 'is-warn'
                        : activeMove.accepted
                          ? 'is-ok'
                          : 'is-bad'
                    }`}
                  >
                    Step {activeMove.step + 1} ·{' '}
                    {isProposing
                      ? 'Proposing…'
                      : `${
                          Number.isFinite(activeMove.deltaU)
                            ? `ΔU=${activeMove.deltaU >= 0 ? '+' : ''}${activeMove.deltaU.toFixed(2)} · `
                            : 'Wall · '
                        }${activeMove.accepted ? 'Accept ✓' : 'Reject ✗'}`}
                  </span>
                ) : null}
              </div>
              <p className="viz-card-desc">
                Background shows negative log-posterior{' '}
                <MathFormula tex="U(\boldsymbol{\theta}) = L(\boldsymbol{\theta}) + \text{prior}" />{' '}
                (drag blue <MathFormula tex="\boldsymbol{\mu}_0" /> when paused); top &amp; right
                marginals converge vs. dashed pink Laplace.
              </p>
              <div className="viz-plot-host">
                <CostLandscapePlot
                  costGrid={landscape.postGrid}
                  contours={landscape.contours}
                  bounds={bounds}
                  xLabel={p0Sym}
                  yLabel={p1Sym}
                  optimum={landscape.lap.thetaMap}
                  showFold={Boolean(model.exchangeSymmetric)}
                  scatterLayers={scatterLayers}
                  polylines={polylines}
                  arrows={arrows}
                  ringMarkers={ringMarkers}
                  marginals={marginals}
                  secondaryMarkers={secondaryMarkers}
                  draggableMarker={draggablePriorMarker}
                  highlightPoint={currentWalkerPos}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#0f766e' }} />
                  Samples
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#334155" />
                  <MathFormula tex="2\sigma_{\mathrm{prop}}" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="arrow" color="#059669" />
                  Acc. / <LegendSwatch kind="arrow" color="#e11d48" /> Rej.
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#db2777" />
                  Laplace
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-triangle" style={{ borderBottomColor: '#356ba3' }} />
                  <LegendSwatch kind="dotted" color="#356ba3" />
                  Prior (<MathFormula tex="1\sigma" />)
                </span>
              </div>
            </figure>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Input–Output Space: Posterior Predictive Band ({Math.round(confidence * 100)}%)
                </span>
              </div>
              <p className="viz-card-desc">
                MCMC parameter draws form an asymmetric teal epistemic band vs. dashed pink 1C
                Laplace bounds and the live walker curve.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={baseModel.inputDomain}
                  yDomain={ioYDomain}
                  height={374}
                  bands={
                    postBand.lower.length > 0
                      ? [
                          {
                            t: postBand.tEval,
                            lower: postBand.lower,
                            upper: postBand.upper,
                            color: '#0f766e',
                            opacity: 0.24,
                          },
                        ]
                      : []
                  }
                  curves={[
                    ...postBand.sampleCurves.slice(0, 18).map((yVals) => ({
                      t: postBand.tEval,
                      y: yVals,
                      color: '#0f766e',
                      width: 0.85,
                      opacity: 0.2,
                    })),
                    {
                      t: landscape.lapBand.tEval,
                      y: landscape.lapBand.confLower,
                      color: '#db2777',
                      width: 1.5,
                      dashed: true,
                    },
                    {
                      t: landscape.lapBand.tEval,
                      y: landscape.lapBand.confUpper,
                      color: '#db2777',
                      width: 1.5,
                      dashed: true,
                    },
                    {
                      t: landscape.tGrid,
                      y: activeWalkerCurve,
                      color: '#4f46e5',
                      width: 2.0,
                    },
                  ]}
                  points={[
                    {
                      t: obsT,
                      y: obsData,
                      color: '#c2410c',
                      radius: 3.8,
                    },
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-band" style={{ background: '#0f766e' }} />
                  MH {Math.round(confidence * 100)}% band
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#4f46e5" />
                  Active state
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#db2777" />
                  1C Laplace band
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#c2410c' }} />
                  Data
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
              setDiagTab('trace');
              setStepScale(0.16);
              setPriorStd(1.5);
              const [d0, d1] = defaultPriorMeanForModel('rational', 'raw', bounds);
              setPriorMu0(d0);
              setPriorMu1(d1);
              setSeed(17);
              setSpeed(1.0);
              setIsPlaying(false);
            }}
            selectId="m2-mh-model"
          />

          <div className={isLocked ? 'sidebar-card is-locked' : 'sidebar-card'}>
            <div className="sidebar-card-title">
              <span>MH Sampler Controls</span>
              {isLocked ? (
                <SidebarLockBadge />
              ) : (
                <button
                  type="button"
                  className="chip-btn"
                  style={{ textTransform: 'none', whiteSpace: 'nowrap' }}
                  onClick={() => setSeed((s) => s + 13)}
                  title="Re-run Metropolis–Hastings with a fresh random stream"
                >
                  Resample
                </button>
              )}
            </div>

            <div className={isLocked ? 'sidebar-lock-group is-locked' : 'sidebar-lock-group'}>
              <div className="toggle-row">
                <span>Step Preset</span>
                <div className="chip-group">
                  {(
                    [
                      [0.025, 'Small'],
                      [0.16, 'Tuned'],
                      [0.95, 'Large'],
                    ] as const
                  ).map(([val, lbl]) => (
                    <button
                      key={lbl}
                      type="button"
                      className={
                        Math.abs(stepScale - val) < 0.01 ? 'chip-btn is-accent' : 'chip-btn'
                      }
                      disabled={isLocked}
                      onClick={() => setStepScale(val)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              <label className={isLocked ? 'slider-row is-disabled' : 'slider-row'}>
                <span>
                  Step <MathFormula tex="\sigma_{\mathrm{prop}}" />
                </span>
                <input
                  type="range"
                  min={0.02}
                  max={1.1}
                  step={0.01}
                  disabled={isLocked}
                  value={stepScale}
                  onChange={(e) => setStepScale(Number(e.target.value))}
                />
                <span className="slider-val">{stepScale.toFixed(2)}</span>
              </label>

              <PriorControls
                bounds={bounds}
                priorStd={priorStd}
                priorMu0={clampedMu0}
                priorMu1={clampedMu1}
                onSetPriorStd={setPriorStd}
                onSetPriorMu0={setPriorMu0}
                onSetPriorMu1={setPriorMu1}
                onPinToBestFit={() => {
                  setPriorMu0(Number(landscape.mle.theta[0].toFixed(2)));
                  setPriorMu1(Number(landscape.mle.theta[1].toFixed(2)));
                }}
                minSigma={0.35}
                maxSigma={3.0}
                disabled={isLocked}
              />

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
            </div>

            <div className="sidebar-subdivider">
              <label className="slider-row">
                <span>Speed</span>
                <input
                  type="range"
                  min={0.5}
                  max={15}
                  step={0.5}
                  value={speed}
                  onChange={(e) => setSpeed(Number(e.target.value))}
                />
                <span className="slider-val">{speed.toFixed(1)}×</span>
              </label>
            </div>
          </div>
        </aside>
      </div>
    </section>
  );
}
