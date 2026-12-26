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

type EnsStep = 1 | 2 | 3 | 4;
type RightTab = 'trace' | 'pred';

const INITIAL_WARMUP_STEPS = 120;
const BATCH_ADD_STEPS = 250;

const STEP_META: Readonly<Record<EnsStep, { readonly tex: string; readonly copy: ReactNode }>> = {
  1: {
    tex: String.raw`\boldsymbol{\theta} \mapsto A\boldsymbol{\theta} + \mathbf{b} \quad\Longrightarrow\quad \tau_{\mathrm{int}}(A\boldsymbol{\theta}+\mathbf{b}) = \tau_{\mathrm{int}}(\boldsymbol{\theta})`,
    copy: (
      <>
        <strong>Escaping Isotropic Canyons:</strong> In <strong>4A</strong>, an isotropic proposal
        circle had to shrink down to the narrowest stiff direction, crippling progress along the
        sloppy axis. <strong>Affine-invariant ensemble sampling</strong> (
        <a
          href="https://doi.org/10.2140/camcos.2010.5.65"
          target="_blank"
          rel="noreferrer"
          className="representation-link"
        >
          Goodman &amp; Weare, 2010
        </a>
        ) evolves an interacting swarm of <MathFormula tex="K" /> walkers whose proposals adapt
        automatically to any linear stretching or rotation of parameter space—<strong>without
        gradients</strong>.
      </>
    ),
  },
  2: {
    tex: String.raw`\boldsymbol{\theta}_w' = \boldsymbol{\theta}_j + Z\,(\boldsymbol{\theta}_w - \boldsymbol{\theta}_j), \qquad g(z) \propto \frac{1}{\sqrt{z}},\; z \in [1/a,\, a]`,
    copy: (
      <>
        <strong>How the Stretch Move Works:</strong> Partition the <MathFormula tex="K" /> walkers
        into two halves. To update walker <MathFormula tex="\boldsymbol{\theta}_w" />, pick a random
        partner <MathFormula tex="\boldsymbol{\theta}_j" /> from the complementary half and propose{' '}
        <MathFormula tex="\boldsymbol{\theta}_w'" /> along the straight line through them, rescaling
        their separation by <MathFormula tex="Z \in [1/a, a]" />. Because both walkers already lie
        in the valley, that ray naturally points along the sloppy ridge.{' '}
        <em>(Use ▶ Animate or Next → to watch partner rays align with the canyon.)</em>
      </>
    ),
  },
  3: {
    tex: String.raw`\alpha = \min\!\Big(1,\; Z^{P-1}\,\frac{p(\boldsymbol{\theta}_w'\mid\mathbf{y})}{p(\boldsymbol{\theta}_w\mid\mathbf{y})}\Big), \qquad P = 2`,
    copy: (
      <>
        <strong>Maintaining Detailed Balance:</strong> Stretching coordinates radially away from{' '}
        <MathFormula tex="\boldsymbol{\theta}_j" /> by <MathFormula tex="Z" /> expands or contracts
        a local <MathFormula tex="P" />-dimensional volume element by{' '}
        <MathFormula tex="Z^{P-1}" /> (simply <MathFormula tex="Z" /> in 2D). Multiplying the
        posterior ratio by this Jacobian factor balances forward and reverse moves so the stationary
        distribution equals the exact posterior with zero hand-tuned covariance.
      </>
    ),
  },
  4: {
    tex: String.raw`\tau_{\mathrm{int}}^{\mathrm{ens}} \ll \tau_{\mathrm{int}}^{\mathrm{MH}} \qquad\Longrightarrow\qquad \mathrm{ESS}_{\mathrm{ens}} \gg \mathrm{ESS}_{\mathrm{MH}}`,
    copy: (
      <>
        <strong>Strengths &amp; Limits vs. MH:</strong> On tilted or rescaled valleys, stretch
        moves cut autocorrelation time <MathFormula tex="\tau_{\mathrm{int}}" /> sharply and boost
        ESS over isotropic MH at the same step budget. However, straight rays still clip sharply
        curved banana walls (<strong>4C HMC</strong>) and struggle to cross empty barriers between
        separated modes (<strong>4D Tempering</strong>). <em>(Compare Ensemble vs. MH live in the
        ACF and Trace plots.)</em>
      </>
    ),
  },
};

function speedToRate(speed: number): number {
  return speed <= 2 ? 0.95 * speed : 1.9 + Math.pow(speed - 2, 1.7) * 0.95;
}

export function SubpageMcmcEnsemble({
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
  const [step, setStep] = useState<EnsStep>(1);
  const [rightTab, setRightTab] = useState<RightTab>('trace');
  const [stretchA, setStretchA] = useState(2.0);
  const [nWalkers, setNWalkers] = useState(12);
  const [priorStd, setPriorStd] = useState(1.5);
  const [priorMu0, setPriorMu0] = useState(
    () => defaultPriorMeanForModel(baseModel.id, paramMode, bounds)[0],
  );
  const [priorMu1, setPriorMu1] = useState(
    () => defaultPriorMeanForModel(baseModel.id, paramMode, bounds)[1],
  );
  const [seed, setSeed] = useState(23);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1.0);
  const [phase, setPhase] = useState(0.8);
  const [streamVersion, setStreamVersion] = useState(0);
  const [diagVersion, setDiagVersion] = useState(0);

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
      nWalkers,
      stretchA,
      seed,
    }),
    [model, obsT, obsData, sigma, bounds, landscape.lap.thetaMap, landscape.priorMean, priorStd, nWalkers, stretchA, seed],
  );

  const ensRef = useRef<McmcStream | null>(null);
  const mhRef = useRef<McmcStream | null>(null);
  const configKeyRef = useRef<object | null>(null);
  const phaseRef = useRef(0.8);
  const singleStepRef = useRef(false);
  const lastDiagTimeRef = useRef(0);

  if (configKeyRef.current !== streamConfig || ensRef.current === null || mhRef.current === null) {
    const es = createMcmcStream({ ...streamConfig, sampler: 'ensemble' });
    const ms = createMcmcStream({
      ...streamConfig,
      sampler: 'mh',
      stepScale: 0.14,
      seed: streamConfig.seed + 5,
    });
    es.advance(INITIAL_WARMUP_STEPS);
    ms.advance(INITIAL_WARMUP_STEPS);
    ensRef.current = es;
    mhRef.current = ms;
    configKeyRef.current = streamConfig;
    phaseRef.current = 0.8;
  }

  useEffect(() => {
    singleStepRef.current = false;
    setIsPlaying(false);
    setPhase(0.8);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
  }, [streamConfig]);

  useRafLoop(isPlaying, (dt) => {
    const es = ensRef.current;
    const ms = mhRef.current;
    if (!es || !ms) return;

    if (singleStepRef.current) {
      const stepRate = 1.0 * Math.min(Math.max(speed, 0.5), 1.5);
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
    const nextTotal = phaseRef.current + dt * rate;
    const wholeSteps = Math.min(16, Math.floor(nextTotal));
    const frac = nextTotal - Math.floor(nextTotal);

    if (wholeSteps > 0) {
      es.advance(wholeSteps);
      ms.advance(wholeSteps);
      setStreamVersion((v) => v + 1);
      const now = performance.now();
      if (speed <= 2 || now - lastDiagTimeRef.current >= 180) {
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
    ensRef.current?.advance(1);
    mhRef.current?.advance(1);
    singleStepRef.current = true;
    phaseRef.current = 0;
    setPhase(0);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
    setIsPlaying(true);
  };

  const handleAddBatch = () => {
    singleStepRef.current = false;
    ensRef.current?.advance(BATCH_ADD_STEPS);
    mhRef.current?.advance(BATCH_ADD_STEPS);
    phaseRef.current = 0.8;
    setPhase(0.8);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
  };

  const handleResetToZero = () => {
    singleStepRef.current = false;
    setIsPlaying(false);
    const es = createMcmcStream({ ...streamConfig, sampler: 'ensemble' });
    const ms = createMcmcStream({
      ...streamConfig,
      sampler: 'mh',
      stepScale: 0.14,
      seed: streamConfig.seed + 5,
    });
    ensRef.current = es;
    mhRef.current = ms;
    phaseRef.current = 0.999;
    setPhase(0);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
  };

  const ensStream = ensRef.current!;
  const mhStream = mhRef.current!;

  const diagSnapshot = useMemo(() => {
    void diagVersion;
    const ensDiag = ensStream.getDiagnostics();
    const mhDiag = mhStream.getDiagnostics();
    const ensTrace = ensStream.getTracePlotData(0, 1, 260);
    const mhTrace = mhStream.getTracePlotData(0, 1, 260);
    const postBand = ensStream.getPredictionBand(landscape.tGrid, confidence);
    const maxLag = Math.min(ensDiag.acfCurve0.length, mhDiag.acfCurve0.length);
    const lagAxis = Array.from({ length: maxLag }, (_, i) => i);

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

    return { ensDiag, mhDiag, ensTrace, mhTrace, postBand, lagAxis, ioYDomain };
  }, [diagVersion, ensStream, mhStream, landscape.tGrid, landscape.lapBand, obsData, confidence]);

  const liveVisual = useMemo(() => {
    void streamVersion;
    return {
      stepCount: ensStream.getStepCount(),
      totalDraws: ensStream.getTotalDraws(),
      hists: ensStream.getHistograms(),
      cloud: ensStream.getCloud(),
      ghostRays: ensStream.getGhostRays(),
      activeMove: ensStream.getLastEnsMove(),
      prevSwarm: ensStream.getPrevSwarm(),
      currSwarm: ensStream.getCurrSwarm(),
    };
  }, [streamVersion, ensStream]);

  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';
  const p0Tex = model.parameters[0]?.latex ?? '\\theta_1';
  const { ensDiag, mhDiag, ensTrace, mhTrace, postBand, lagAxis, ioYDomain } = diagSnapshot;
  const activeMove = liveVisual.activeMove;

  const ensMinEss = Number.isFinite(ensDiag.ess[0]) ? Math.min(...ensDiag.ess) : NaN;
  const mhMinEss = Number.isFinite(mhDiag.ess[0]) ? Math.min(...mhDiag.ess) : NaN;
  const speedup =
    Number.isFinite(ensMinEss) && Number.isFinite(mhMinEss)
      ? ensMinEss / Math.max(mhMinEss, 1)
      : NaN;

  // Phases: [0, 0.36) aim ray & slide proposal -> [0.36, 0.86) glide walker & swarm -> [0.86, 1) settle
  const isFastMode = isPlaying && !singleStepRef.current && speed >= 5;
  const effPhase = isFastMode ? 0.78 : phase;
  const isAiming = effPhase < 0.36;
  const aimProg = easeInOutCubic(Math.min(1, effPhase / 0.36));
  const glideProg = easeInOutCubic(Math.max(0, Math.min(1, (effPhase - 0.36) / 0.50)));

  const currentWalkerPos: readonly [number, number] = activeMove
    ? activeMove.accepted && !isAiming
      ? lerpPt(activeMove.from, activeMove.proposed, glideProg)
      : activeMove.from
    : landscape.lap.thetaMap;

  const proposalTip: readonly [number, number] | null = activeMove
    ? isAiming
      ? lerpPt(activeMove.from, activeMove.proposed, aimProg)
      : activeMove.proposed
    : null;

  const proposalOpacity = !activeMove
    ? 0
    : isAiming
      ? 0.92
      : activeMove.accepted
        ? Math.max(0.25, 1 - glideProg * 0.65)
        : Math.max(0, 1 - glideProg * 0.95);

  const half = Math.floor(nWalkers / 2);
  const interpolatedSwarm = useMemo(() => {
    const prev = liveVisual.prevSwarm;
    const curr = liveVisual.currSwarm;
    return curr.map((pt, w) => {
      if (w === 0) return currentWalkerPos;
      if (isAiming || !prev[w]) return prev[w] ?? pt;
      return lerpPt(prev[w]!, pt, glideProg);
    });
  }, [liveVisual.prevSwarm, liveVisual.currSwarm, currentWalkerPos, isAiming, glideProg]);

  const swarmGroupA = interpolatedSwarm.slice(0, half);
  const swarmGroupB = interpolatedSwarm.slice(half);

  const scatterLayers: ScatterLayer[] = [
    {
      points: liveVisual.cloud,
      color: '#0f766e',
      radius: 2.1,
      opacity: 0.36,
    },
    {
      points: swarmGroupA,
      color: '#2563eb',
      radius: 3.5,
      opacity: 0.9,
    },
    {
      points: swarmGroupB,
      color: '#d97706',
      radius: 3.5,
      opacity: 0.9,
    },
  ];

  const polylines: PolylineLayer[] = [
    { points: landscape.priorCircle, color: '#356ba3', width: 1.45, dashArray: '2 3', opacity: 0.8 },
  ];
  if (landscape.lapEllipse.length > 0) {
    polylines.push({ points: landscape.lapEllipse, color: '#db2777', width: 1.9, dashed: true });
  }
  const invA = 1 / stretchA;
  liveVisual.ghostRays.forEach((gr, gi) => {
    const dx = gr.from[0] - gr.partner[0];
    const dy = gr.from[1] - gr.partner[1];
    polylines.push({
      points: [
        [gr.partner[0] + invA * dx, gr.partner[1] + invA * dy],
        [gr.partner[0] + stretchA * dx, gr.partner[1] + stretchA * dy],
      ],
      color: '#d97706',
      width: 1.4,
      dashArray: '4 3',
      opacity: gi === 0 ? 0.28 : 0.14,
    });
  });
  if (activeMove) {
    const dx = activeMove.from[0] - activeMove.partner[0];
    const dy = activeMove.from[1] - activeMove.partner[1];
    const rayLo: [number, number] = [
      activeMove.partner[0] + invA * dx,
      activeMove.partner[1] + invA * dy,
    ];
    const rayHi: [number, number] = [
      activeMove.partner[0] + stretchA * dx,
      activeMove.partner[1] + stretchA * dy,
    ];
    const rayEnd = isAiming ? lerpPt(activeMove.from, rayHi, aimProg) : rayHi;
    const rayStart = isAiming ? lerpPt(activeMove.from, rayLo, aimProg) : rayLo;
    polylines.push({
      points: [activeMove.partner, rayStart],
      color: '#64748b',
      width: 1.25,
      dashArray: '2 3',
      opacity: 0.78,
    });
    polylines.push({
      points: [rayStart, rayEnd],
      color: '#d97706',
      width: 2.1,
      dashArray: '5 3',
      opacity: isAiming ? 0.92 : Math.max(0.28, 0.92 * (1 - glideProg * 0.65)),
    });
  }

  const arrows: ArrowLayer[] =
    activeMove && proposalTip && proposalOpacity > 0.03
      ? [
          {
            from: activeMove.from,
            to: proposalTip,
            color: isAiming ? '#334155' : activeMove.accepted ? '#059669' : '#e11d48',
            width: 2.3,
            opacity: proposalOpacity,
            head: true,
          },
        ]
      : [];

  const secondaryMarkers = activeMove
    ? [
        { pt: activeMove.partner, color: '#d97706', shape: 'square' as const, opacity: 0.95 },
        ...(proposalTip && proposalOpacity > 0.04
          ? [
              {
                pt: proposalTip,
                color: isAiming ? '#334155' : activeMove.accepted ? '#059669' : '#e11d48',
                shape:
                  isAiming || activeMove.accepted ? ('circle' as const) : ('triangle' as const),
                opacity: proposalOpacity,
              },
            ]
          : []),
      ]
    : [];

  const ringMarkers: RingMarker[] = [];
  if (activeMove && !isFastMode) {
    ringMarkers.push({
      pt: activeMove.partner,
      radiusPx: 9 + Math.sin(effPhase * Math.PI) * 2.5,
      color: '#d97706',
      opacity: 0.55,
      width: 1.5,
    });
    if (!isAiming && effPhase < 0.88) {
      ringMarkers.push({
        pt: activeMove.proposed,
        radiusPx: 6 + glideProg * (activeMove.accepted ? 15 : 10),
        color: activeMove.accepted ? '#059669' : '#e11d48',
        opacity: Math.max(0, 0.85 * (1 - glideProg)),
        width: 1.8,
        dashed: !activeMove.accepted,
      });
    }
  }

  const marginals: MarginalHistogramConfig = {
    binsX: liveVisual.hists.binsX,
    binsY: liveVisual.hists.binsY,
    refGaussianX: [landscape.lap.thetaMap[0], landscape.lap.marginalStd[0]],
    refGaussianY: [landscape.lap.thetaMap[1], landscape.lap.marginalStd[1]],
    color: '#0f766e',
    refColor: '#db2777',
  };

  const activeStep = STEP_META[step];

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top Row: Guided Derivation + Speedup Metrics (left) & Live Head-to-Head ACF (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <h2>4B · Affine-Invariant Ensemble Sampling</h2>

              <div className="m1-controls-bar is-stacked">
                <div className="chip-group" role="group" aria-label="Ensemble derivation steps">
                  {(
                    [
                      [1, '1. Affine Invariance'],
                      [2, '2. Stretch Move'],
                      [3, <>3. Volume <MathFormula tex="Z^{P-1}" /></>],
                      [4, '4. vs. MH'],
                    ] as readonly (readonly [EnsStep, ReactNode])[]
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
                    onClick={() => setStep((s) => (s === 4 ? 1 : ((s + 1) as EnsStep)))}
                    title="Advance derivation step"
                  >
                    Step →
                  </button>
                </div>

                <div className="chip-group" role="group" aria-label="Ensemble live streaming controls">
                  <button
                    type="button"
                    className={
                      isPlaying && !singleStepRef.current
                        ? 'chip-btn is-accent is-fixed-play'
                        : 'chip-btn is-fixed-play'
                    }
                    onClick={handleTogglePlay}
                    title="Stream unlimited Goodman–Weare stretch moves live"
                  >
                    {isPlaying && !singleStepRef.current ? '⏸ Pause' : '▶ Animate'}
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={handleStepOnce}
                    title="Animate 1 exact stretch move"
                  >
                    Next →
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={handleAddBatch}
                    title={`Instantly draw +${BATCH_ADD_STEPS} steps without animation`}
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
                <div className="metric-box is-accent">
                  <span className="metric-label">Ensemble ESS</span>
                  <span className="metric-value">
                    {Number.isFinite(ensMinEss) ? ensMinEss.toFixed(0) : '—'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">MH Min ESS</span>
                  <span className="metric-value">
                    {Number.isFinite(mhMinEss) ? mhMinEss.toFixed(0) : '—'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">ESS Speedup</span>
                  <span className="metric-value">
                    {Number.isFinite(speedup) ? `${speedup.toFixed(1)}×` : '—'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Multivar. <MathFormula tex="\hat{R}^p" />
                  </span>
                  <span className="metric-value">
                    {Number.isFinite(ensDiag.rhatMulti) ? ensDiag.rhatMulti.toFixed(2) : '—'}
                  </span>
                </div>
              </div>
            </div>

            {/* Top-Right: Live ACF Overlay (Ensemble vs. MH) */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Live Autocorrelation <MathFormula tex="c(\tau)" />: Ensemble vs. Random-Walk MH
                </span>
                <span className={`status-pill ${Number.isFinite(speedup) && speedup >= 1.2 ? 'is-ok' : 'is-warn'}`}>
                  {Number.isFinite(ensDiag.autocorrTime[0]) && Number.isFinite(mhDiag.autocorrTime[0]) ? (
                    <>
                      <MathFormula tex="\tau_{\mathrm{int}}" />:{' '}
                      {ensDiag.autocorrTime[0].toFixed(1)} vs. {mhDiag.autocorrTime[0].toFixed(1)}
                    </>
                  ) : (
                    'Cleared'
                  )}
                </span>
              </div>
              <p className="viz-card-desc">
                Same posterior, same <MathFormula tex={`K=${nWalkers}`} /> walkers, same{' '}
                {liveVisual.stepCount} steps: faster decay means far more independent draws per step.
              </p>
              <div className="viz-plot-host">
                <LineChartPlot
                  height={220}
                  xLabel="Lag τ (steps)"
                  yLabel="ACF c(τ)"
                  yDomain={[-0.25, 1.05]}
                  hLines={[{ y: 0, color: '#64748b', dashed: true }]}
                  lines={[
                    {
                      x: lagAxis,
                      y: mhDiag.acfCurve0.slice(0, lagAxis.length),
                      color: '#d97706',
                      width: 2.0,
                      dashed: true,
                    },
                    {
                      x: lagAxis,
                      y: ensDiag.acfCurve0.slice(0, lagAxis.length),
                      color: '#0f766e',
                      width: 2.3,
                    },
                  ]}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color="#0f766e" />
                  Ensemble (<MathFormula tex={`a = ${stretchA.toFixed(1)}`} />)
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#d97706" />
                  Isotropic MH (4A ref.)
                </span>
              </div>
            </figure>
          </div>

          {/* Bottom Row: Stretch-Move Geometry + Live Marginals (left) & Live Trace vs MH / Prediction Band (right) */}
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
                      isAiming ? 'is-warn' : activeMove.accepted ? 'is-ok' : 'is-bad'
                    }`}
                  >
                    Step {activeMove.step + 1} ·{' '}
                    <MathFormula tex={`Z = ${activeMove.z.toFixed(2)}`} /> ·{' '}
                    {isAiming ? 'Stretching…' : activeMove.accepted ? 'Accept ✓' : 'Reject ✗'}
                  </span>
                ) : null}
              </div>
              <p className="viz-card-desc">
                Surface shows negative log-posterior{' '}
                <MathFormula tex="U(\boldsymbol{\theta}) = L + \text{prior}" />. Active walker
                glides along the amber ray; marginals match pink Laplace.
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
                  <span className="swatch-dot" style={{ background: '#2563eb' }} />
                  A / <span className="swatch-dot" style={{ background: '#d97706' }} /> B
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#d97706" />
                  Ray
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="arrow" color="#059669" />
                  Move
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
                  {rightTab === 'trace' ? (
                    <>
                      Live Mixing Trace (<MathFormula tex={p0Tex} />): Ensemble vs. MH
                    </>
                  ) : (
                    `Input–Output Space: Posterior Band (${Math.round(confidence * 100)}%)`
                  )}
                </span>
                <div className="chip-group" role="group" aria-label="Right panel view">
                  <button
                    type="button"
                    className={rightTab === 'trace' ? 'chip-btn is-accent' : 'chip-btn'}
                    style={{ padding: '1px 7px', fontSize: 10.5 }}
                    onClick={() => setRightTab('trace')}
                  >
                    Trace vs. MH
                  </button>
                  <button
                    type="button"
                    className={rightTab === 'pred' ? 'chip-btn is-accent' : 'chip-btn'}
                    style={{ padding: '1px 7px', fontSize: 10.5 }}
                    onClick={() => setRightTab('pred')}
                  >
                    Prediction Band
                  </button>
                </div>
              </div>
              <p className="viz-card-desc">
                {rightTab === 'trace'
                  ? 'Grows rightward live: rapid fuzzy “hairy caterpillar” oscillation (teal) contrasts sharply with sluggish MH drift (amber dashed).'
                  : 'Live posterior draws push forward into an asymmetric teal prediction band compared against dashed pink 1C Laplace bounds.'}
              </p>
              <div className="viz-plot-host">
                {rightTab === 'trace' ? (
                  <LineChartPlot
                    height={374}
                    xLabel="Step t"
                    yLabel={p0Sym}
                    xDomain={[0, Math.max(20, liveVisual.stepCount)]}
                    lines={[
                      {
                        x: mhTrace.x,
                        y: mhTrace.series[0] ?? [],
                        color: '#d97706',
                        width: 1.5,
                        dashed: true,
                        opacity: 0.85,
                      },
                      {
                        x: ensTrace.x,
                        y: ensTrace.series[0] ?? [],
                        color: '#0f766e',
                        width: 1.6,
                        opacity: 0.92,
                      },
                    ]}
                  />
                ) : (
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
                      ...(postBand.mean.length > 0
                        ? [
                            {
                              t: postBand.tEval,
                              y: postBand.mean,
                              color: '#0f766e',
                              width: 2.0,
                            },
                          ]
                        : []),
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
                )}
              </div>
              <div className="viz-legend">
                {rightTab === 'trace' ? (
                  <>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="solid" color="#0f766e" />
                      Ensemble walker 1
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="dashed" color="#d97706" />
                      MH walker 1 (4A ref.)
                    </span>
                  </>
                ) : (
                  <>
                    <span className="viz-legend-item">
                      <span className="swatch-band" style={{ background: '#0f766e' }} />
                      Ensemble {Math.round(confidence * 100)}% band
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="dashed" color="#db2777" />
                      1C Laplace band
                    </span>
                    <span className="viz-legend-item">
                      <span className="swatch-dot" style={{ background: '#c2410c' }} />
                      Data
                    </span>
                  </>
                )}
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
              setRightTab('trace');
              setStretchA(2.0);
              setNWalkers(12);
              setPriorStd(1.5);
              const [d0, d1] = defaultPriorMeanForModel('rational', 'raw', bounds);
              setPriorMu0(d0);
              setPriorMu1(d1);
              setSeed(23);
              setSpeed(1.0);
              setIsPlaying(false);
            }}
            selectId="m2-ens-model"
          />

          <div className={isLocked ? 'sidebar-card is-locked' : 'sidebar-card'}>
            <div className="sidebar-card-title">
              <span>Ensemble Controls</span>
              {isLocked ? (
                <SidebarLockBadge />
              ) : (
                <button
                  type="button"
                  className="chip-btn"
                  style={{ textTransform: 'none', whiteSpace: 'nowrap' }}
                  onClick={() => setSeed((s) => s + 13)}
                  title="Re-run ensemble & MH reference with a fresh random stream"
                >
                  Resample
                </button>
              )}
            </div>

            <div className={isLocked ? 'sidebar-lock-group is-locked' : 'sidebar-lock-group'}>
              <label className={isLocked ? 'slider-row is-disabled' : 'slider-row'}>
                <span>
                  Stretch <MathFormula tex="a" />
                </span>
                <input
                  type="range"
                  min={1.3}
                  max={3.5}
                  step={0.1}
                  disabled={isLocked}
                  value={stretchA}
                  onChange={(e) => setStretchA(Number(e.target.value))}
                />
                <span className="slider-val">{stretchA.toFixed(1)}</span>
              </label>

              <div className="toggle-row">
                <span>
                  Walkers <MathFormula tex="K" />
                </span>
                <div className="chip-group">
                  {[8, 12, 16].map((k) => (
                    <button
                      key={k}
                      type="button"
                      className={nWalkers === k ? 'chip-btn is-accent' : 'chip-btn'}
                      disabled={isLocked}
                      onClick={() => setNWalkers(k)}
                    >
                      {k}
                    </button>
                  ))}
                </div>
              </div>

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
