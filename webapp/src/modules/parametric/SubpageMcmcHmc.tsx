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

type HmcStep = 1 | 2 | 3 | 4;
type TopTab = 'energy' | 'acf';
type RightTab = 'pred' | 'trace';

const INITIAL_WARMUP_STEPS = 90;
const BATCH_ADD_STEPS = 250;
const GHOST_OPACITIES = [0.42, 0.28, 0.18, 0.11, 0.06] as const;

const STEP_META: Readonly<Record<HmcStep, { readonly tex: string; readonly copy: ReactNode }>> = {
  1: {
    tex: String.raw`H(\boldsymbol{\theta},\mathbf{p}) = U(\boldsymbol{\theta}) + K(\mathbf{p}), \qquad K(\mathbf{p}) = \tfrac{1}{2}\|\mathbf{p}\|^2, \qquad \mathbf{p}_0 \sim \mathcal{N}(\mathbf{0}, I)`,
    copy: (
      <>
        <strong>Replacing Random Walks with Momentum:</strong> Random-walk MH explores diffusively
        (distance grows only as <MathFormula tex="\sqrt{N}" />). <strong>HMC</strong> turns sampling
        into frictionless classical mechanics: treat <MathFormula tex="U(\boldsymbol{\theta})" /> as
        potential energy, draw a random Gaussian momentum <MathFormula tex="\mathbf{p}_0" />, and
        let the gradient force <MathFormula tex="-\nabla U(\boldsymbol{\theta})" /> steer the
        particle coherently along contours of total energy <MathFormula tex="H = U + K" />.
      </>
    ),
  },
  2: {
    tex: String.raw`\mathbf{p}_{\ell+\frac{1}{2}} = \mathbf{p}_\ell - \tfrac{\varepsilon}{2}\nabla U(\boldsymbol{\theta}_\ell), \quad \boldsymbol{\theta}_{\ell+1} = \boldsymbol{\theta}_\ell + \varepsilon\mathbf{p}_{\ell+\frac{1}{2}}, \quad \alpha = \min(1, e^{-\Delta H})`,
    copy: (
      <>
        <strong>How Leapfrog Integration Works:</strong> HMC simulates <MathFormula tex="L" />{' '}
        discrete <strong>symplectic leapfrog</strong> steps of size{' '}
        <MathFormula tex="\varepsilon" />, alternating half-step momentum kicks from{' '}
        <MathFormula tex="-\nabla U" /> with full-step position drifts{' '}
        <MathFormula tex="\varepsilon\mathbf{p}" />. Because leapfrog is time-reversible and
        volume-preserving, total energy <MathFormula tex="H = U + K" /> stays nearly conserved,
        allowing distant curved jumps with high acceptance <MathFormula tex="\alpha" />.{' '}
        <em>(Use ▶ Animate or Next → to watch the marble roll while U and K trade energy.)</em>
      </>
    ),
  },
  3: {
    tex: String.raw`\text{Large } \varepsilon \Rightarrow \Delta H \text{ explodes}; \qquad \text{Large } L \Rightarrow \text{U-turns} \;(\text{solved in practice by NUTS})`,
    copy: (
      <>
        <strong>Tuning <MathFormula tex="\varepsilon, L" /> &amp; NUTS:</strong> If step size{' '}
        <MathFormula tex="\varepsilon" /> is <strong>too large</strong>, discretization error
        destroys energy conservation (<MathFormula tex="\Delta H" /> spikes) and moves reject. If{' '}
        <MathFormula tex="L" /> is <strong>too long</strong>, the trajectory bends back in a{' '}
        <strong>U-turn</strong> toward its start, wasting gradient calls. Modern samplers automate{' '}
        <MathFormula tex="L" /> via <strong>NUTS (No-U-Turn Sampler</strong>,{' '}
        <a
          href="https://jmlr.org/papers/v15/hoffman14a.html"
          target="_blank"
          rel="noreferrer"
          className="representation-link"
        >
          Hoffman &amp; Gelman, 2014
        </a>
        ), stopping right before a U-turn. <em>(Compare Big ε and U-Turn in the sidebar.)</em>
      </>
    ),
  },
  4: {
    tex: String.raw`\text{Raw } (\theta > 0) \text{ wall hits} \;\xrightarrow{\text{switch to Log } \ln\theta}\; \text{unconstrained smooth glide}`,
    copy: (
      <>
        <strong>Curved Valleys &amp; Positivity Walls:</strong> Because gradients continuously bend
        the momentum vector, HMC glides cleanly around curved banana valleys where straight-line
        proposals clip the walls. However, hard domain boundaries (such as{' '}
        <MathFormula tex="\theta > 0" /> in Raw space) abruptly reject trajectories that hit them;
        switching to unconstrained <strong>Log (<MathFormula tex="\ln\theta" />)</strong>{' '}
        coordinates removes those walls so trajectories glide freely.{' '}
        <em>(Toggle Raw ↔ Log in the sidebar to see wall hits vanish.)</em>
      </>
    ),
  },
};

function speedToRate(speed: number): number {
  return speed <= 2 ? 0.68 * speed : 1.36 + Math.pow(speed - 2, 1.65) * 0.72;
}

export function SubpageMcmcHmc({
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
  const [step, setStep] = useState<HmcStep>(1);
  const [topTab, setTopTab] = useState<TopTab>('energy');
  const [rightTab, setRightTab] = useState<RightTab>('pred');
  const [eps, setEps] = useState(0.07);
  const [nLeap, setNLeap] = useState(10);
  const [priorStd, setPriorStd] = useState(1.5);
  const [priorMu0, setPriorMu0] = useState(
    () => defaultPriorMeanForModel(baseModel.id, paramMode, bounds)[0],
  );
  const [priorMu1, setPriorMu1] = useState(
    () => defaultPriorMeanForModel(baseModel.id, paramMode, bounds)[1],
  );
  const [seed, setSeed] = useState(31);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1.0);
  const [phase, setPhase] = useState(0.84);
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
      nWalkers: 6,
      hmcStepSize: eps,
      hmcLeapfrogSteps: nLeap,
      seed,
    }),
    [model, obsT, obsData, sigma, bounds, landscape.lap.thetaMap, landscape.priorMean, priorStd, eps, nLeap, seed],
  );

  const hmcRef = useRef<McmcStream | null>(null);
  const mhRef = useRef<McmcStream | null>(null);
  const configKeyRef = useRef<object | null>(null);
  const phaseRef = useRef(0.84);
  const singleStepRef = useRef(false);
  const lastDiagTimeRef = useRef(0);

  if (configKeyRef.current !== streamConfig || hmcRef.current === null || mhRef.current === null) {
    const hs = createMcmcStream({ ...streamConfig, sampler: 'hmc' });
    const ms = createMcmcStream({
      ...streamConfig,
      sampler: 'mh',
      stepScale: 0.14,
      seed: streamConfig.seed + 7,
    });
    hs.advance(INITIAL_WARMUP_STEPS);
    ms.advance(INITIAL_WARMUP_STEPS);
    hmcRef.current = hs;
    mhRef.current = ms;
    configKeyRef.current = streamConfig;
    phaseRef.current = 0.84;
  }

  useEffect(() => {
    singleStepRef.current = false;
    setIsPlaying(false);
    setPhase(0.84);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
  }, [streamConfig]);

  useRafLoop(isPlaying, (dt) => {
    const hs = hmcRef.current;
    const ms = mhRef.current;
    if (!hs || !ms) return;

    if (singleStepRef.current) {
      const stepRate = 0.72 * Math.min(Math.max(speed, 0.5), 1.5);
      const nextPhase = phaseRef.current + dt * stepRate;
      if (nextPhase >= 0.96) {
        phaseRef.current = 0.96;
        setPhase(0.96);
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
    const wholeSteps = Math.min(10, Math.floor(nextTotal));
    const frac = nextTotal - Math.floor(nextTotal);

    if (wholeSteps > 0) {
      hs.advance(wholeSteps);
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
    hmcRef.current?.advance(1);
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
    hmcRef.current?.advance(BATCH_ADD_STEPS);
    mhRef.current?.advance(BATCH_ADD_STEPS);
    phaseRef.current = 0.84;
    setPhase(0.84);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
  };

  const handleResetToZero = () => {
    singleStepRef.current = false;
    setIsPlaying(false);
    const hs = createMcmcStream({ ...streamConfig, sampler: 'hmc' });
    const ms = createMcmcStream({
      ...streamConfig,
      sampler: 'mh',
      stepScale: 0.14,
      seed: streamConfig.seed + 7,
    });
    hmcRef.current = hs;
    mhRef.current = ms;
    phaseRef.current = 0.999;
    setPhase(0);
    setStreamVersion((v) => v + 1);
    setDiagVersion((v) => v + 1);
  };

  const hmcStream = hmcRef.current!;
  const mhStream = mhRef.current!;

  const diagSnapshot = useMemo(() => {
    void diagVersion;
    const hmcDiag = hmcStream.getDiagnostics();
    const mhDiag = mhStream.getDiagnostics();
    const hmcTrace = hmcStream.getTracePlotData(0, 1, 260);
    const mhTrace = mhStream.getTracePlotData(0, 1, 260);
    const postBand = hmcStream.getPredictionBand(landscape.tGrid, confidence);
    const maxLag = Math.min(hmcDiag.acfCurve0.length, mhDiag.acfCurve0.length);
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

    return { hmcDiag, mhDiag, hmcTrace, mhTrace, postBand, lagAxis, ioYDomain };
  }, [diagVersion, hmcStream, mhStream, landscape.tGrid, landscape.lapBand, obsData, confidence]);

  const liveVisual = useMemo(() => {
    void streamVersion;
    return {
      stepCount: hmcStream.getStepCount(),
      totalDraws: hmcStream.getTotalDraws(),
      hists: hmcStream.getHistograms(),
      cloud: hmcStream.getCloud(),
      ghostTrajs: hmcStream.getGhostTrajs(),
      activeTraj: hmcStream.getLastHmcTraj(),
    };
  }, [streamVersion, hmcStream]);

  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';
  const p0Tex = model.parameters[0]?.latex ?? '\\theta_1';
  const { hmcDiag, mhDiag, hmcTrace, mhTrace, postBand, lagAxis, ioYDomain } = diagSnapshot;
  const activeTraj = liveVisual.activeTraj;
  const maxKnot = Math.max(0, (activeTraj?.path.length ?? 1) - 1);

  // Phases: [0, 0.16) kick -> [0.16, 0.78) rolling leapfrog glide -> [0.78, 1) accept/snapback
  const isFastMode = isPlaying && !singleStepRef.current && speed >= 5;
  const effPhase = isFastMode ? 0.84 : phase;
  const isKicking = effPhase < 0.16;
  const isGliding = effPhase >= 0.16 && effPhase < 0.78;
  const finishedFlight = effPhase >= 0.78;
  const kickProg = easeInOutCubic(Math.min(1, effPhase / 0.16));
  const glideU = isKicking
    ? 0
    : isGliding
      ? ((effPhase - 0.16) / 0.62) * maxKnot
      : maxKnot;
  const endProg = easeInOutCubic(Math.max(0, Math.min(1, (effPhase - 0.78) / 0.22)));

  const startPt = activeTraj?.path[0] ?? landscape.lap.thetaMap;
  const endPt = activeTraj?.path[maxKnot] ?? startPt;

  const { visiblePath, activeMarble } = useMemo(() => {
    if (!activeTraj || activeTraj.path.length === 0) {
      return { visiblePath: [] as (readonly [number, number])[], activeMarble: landscape.lap.thetaMap };
    }
    if (isKicking) {
      return { visiblePath: [startPt], activeMarble: startPt };
    }
    if (isGliding) {
      const kLo = Math.floor(glideU);
      const kHi = Math.min(maxKnot, kLo + 1);
      const frac = glideU - kLo;
      const interpPt = lerpPt(activeTraj.path[kLo]!, activeTraj.path[kHi]!, frac);
      return {
        visiblePath: [...activeTraj.path.slice(0, kLo + 1), interpPt],
        activeMarble: interpPt,
      };
    }
    const marblePos = activeTraj.accepted ? endPt : lerpPt(endPt, startPt, endProg);
    return {
      visiblePath: [...activeTraj.path],
      activeMarble: marblePos,
    };
  }, [activeTraj, landscape.lap.thetaMap, isKicking, isGliding, glideU, maxKnot, startPt, endPt, endProg]);

  const [bx, by] = bounds;
  const momScale = 0.095 * Math.min(bx[1] - bx[0], by[1] - by[0]);
  const momNorm = activeTraj
    ? Math.max(Math.hypot(activeTraj.initialMomentum[0], activeTraj.initialMomentum[1]), 1e-6)
    : 1;
  const momFullTip: [number, number] = activeTraj
    ? [
        startPt[0] + (activeTraj.initialMomentum[0] / momNorm) * momScale,
        startPt[1] + (activeTraj.initialMomentum[1] / momNorm) * momScale,
      ]
    : [startPt[0], startPt[1]];
  const momAnimatedTip = isKicking ? lerpPt(startPt, momFullTip, kickProg) : momFullTip;
  const momOpacity = isKicking ? 0.95 : Math.max(0.28, 0.9 - (effPhase - 0.16) * 0.75);

  const trajColor = !finishedFlight
    ? '#4f46e5'
    : activeTraj?.accepted
      ? '#059669'
      : '#e11d48';
  const activeArcOpacity =
    finishedFlight && activeTraj && !activeTraj.accepted
      ? Math.max(0.15, 1 - endProg * 0.85)
      : 0.95;

  const scatterLayers: ScatterLayer[] = [
    {
      points: liveVisual.cloud,
      color: '#0f766e',
      radius: 2.2,
      opacity: 0.38,
    },
    ...(visiblePath.length > 1
      ? [
          {
            points: visiblePath.slice(0, -1),
            color: trajColor,
            radius: 2.3,
            opacity: activeArcOpacity * 0.72,
          },
        ]
      : []),
  ];

  const polylines: PolylineLayer[] = [
    { points: landscape.priorCircle, color: '#356ba3', width: 1.45, dashArray: '2 3', opacity: 0.8 },
  ];
  if (landscape.lapEllipse.length > 0) {
    polylines.push({ points: landscape.lapEllipse, color: '#db2777', width: 1.9, dashed: true });
  }
  liveVisual.ghostTrajs.forEach((tr, gi) => {
    if (tr.path.length < 2) return;
    polylines.push({
      points: tr.path,
      color: tr.accepted ? '#0f766e' : '#e11d48',
      width: 1.5,
      opacity: (GHOST_OPACITIES[gi] ?? 0.06) * (tr.accepted ? 1 : 0.65),
    });
  });
  if (visiblePath.length > 1) {
    polylines.push({
      points: visiblePath,
      color: trajColor,
      width: 2.4,
      opacity: activeArcOpacity,
    });
  }

  const arrows: ArrowLayer[] = activeTraj
    ? [{ from: startPt, to: momAnimatedTip, color: '#d97706', width: 2.1, opacity: momOpacity, head: true }]
    : [];

  const secondaryMarkers = activeTraj
    ? [{ pt: startPt, color: '#d97706', shape: 'square' as const, opacity: 0.92 }]
    : [];

  const ringMarkers: RingMarker[] = [];
  if (activeTraj && !isFastMode) {
    if (isKicking) {
      ringMarkers.push({
        pt: startPt,
        radiusPx: 6 + kickProg * 11,
        color: '#d97706',
        opacity: Math.max(0, 0.85 * (1 - kickProg * 0.75)),
        width: 1.7,
      });
    } else if (finishedFlight) {
      ringMarkers.push({
        pt: endPt,
        radiusPx: 6 + endProg * (activeTraj.accepted ? 16 : 11),
        color: activeTraj.accepted ? '#059669' : '#e11d48',
        opacity: Math.max(0, 0.88 * (1 - endProg)),
        width: 1.9,
        dashed: !activeTraj.accepted,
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

  const energyAxis = useMemo(
    () => Array.from({ length: activeTraj?.totalH.length ?? 0 }, (_, i) => i),
    [activeTraj],
  );

  const marbleCurve = useMemo(
    () => predict(model, activeMarble, landscape.tGrid),
    [model, activeMarble, landscape.tGrid],
  );

  const activeStep = STEP_META[step];

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top Row: Guided Derivation + Live Metrics (left) & Energy H / Live ACF (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <h2>4C · Hamiltonian Monte Carlo (HMC)</h2>

              <div className="m1-controls-bar is-stacked">
                <div className="chip-group" role="group" aria-label="HMC derivation steps">
                  {(
                    [
                      [1, <>1. Physics &amp; <MathFormula tex="H" /></>],
                      [2, '2. Leapfrog'],
                      [3, <>3. <MathFormula tex="\varepsilon, L" /> &amp; NUTS</>],
                      [4, '4. Valleys & Walls'],
                    ] as readonly (readonly [HmcStep, ReactNode])[]
                  ).map(([s, label]) => (
                    <button
                      key={s}
                      type="button"
                      className={step === s ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => {
                        setStep(s);
                        if (s === 2 || s === 3) setTopTab('energy');
                      }}
                    >
                      {label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => setStep((s) => (s === 4 ? 1 : ((s + 1) as HmcStep)))}
                    title="Advance derivation step"
                  >
                    Step →
                  </button>
                </div>

                <div className="chip-group" role="group" aria-label="HMC live streaming controls">
                  <button
                    type="button"
                    className={
                      isPlaying && !singleStepRef.current
                        ? 'chip-btn is-accent is-fixed-play'
                        : 'chip-btn is-fixed-play'
                    }
                    onClick={handleTogglePlay}
                    title="Stream unlimited rolling Hamiltonian trajectories live"
                  >
                    {isPlaying && !singleStepRef.current ? '⏸ Pause' : '▶ Animate'}
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={handleStepOnce}
                    title="Animate 1 exact HMC leapfrog trajectory"
                  >
                    Next →
                  </button>
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={handleAddBatch}
                    title={`Instantly draw +${BATCH_ADD_STEPS} HMC trajectories without animation`}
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
                    {Number.isFinite(hmcDiag.acceptanceRate)
                      ? `${(hmcDiag.acceptanceRate * 100).toFixed(0)}%`
                      : '—'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Mean <MathFormula tex="|\Delta H|" />
                  </span>
                  <span className="metric-value">
                    {Number.isFinite(hmcDiag.meanAbsDeltaH)
                      ? hmcDiag.meanAbsDeltaH.toFixed(3)
                      : '—'}
                  </span>
                </div>
                <div className="metric-box is-accent">
                  <span className="metric-label">Min ESS</span>
                  <span className="metric-value">
                    {Number.isFinite(hmcDiag.ess[0]) ? Math.min(...hmcDiag.ess).toFixed(0) : '—'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Multivar. <MathFormula tex="\hat{R}^p" />
                  </span>
                  <span className="metric-value">
                    {Number.isFinite(hmcDiag.rhatMulti) ? hmcDiag.rhatMulti.toFixed(2) : '—'}
                  </span>
                </div>
              </div>
            </div>

            {/* Top-Right: Hamiltonian Energy Conservation vs. Live ACF */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  {topTab === 'energy' ? (
                    <>
                      Energy Along Shot #{liveVisual.stepCount}: <MathFormula tex="H = U + K" />
                    </>
                  ) : (
                    <>
                      Live Autocorrelation <MathFormula tex="c(\tau)" />: HMC vs. MH
                    </>
                  )}
                </span>
                <div className="chip-group" role="group" aria-label="HMC diagnostic plot switcher">
                  <button
                    type="button"
                    className={topTab === 'energy' ? 'chip-btn is-accent' : 'chip-btn'}
                    style={{ padding: '1px 7px', fontSize: 10.5 }}
                    onClick={() => setTopTab('energy')}
                  >
                    Energy H
                  </button>
                  <button
                    type="button"
                    className={topTab === 'acf' ? 'chip-btn is-accent' : 'chip-btn'}
                    style={{ padding: '1px 7px', fontSize: 10.5 }}
                    onClick={() => setTopTab('acf')}
                  >
                    ACF vs. MH
                  </button>
                </div>
              </div>
              <p className="viz-card-desc">
                {topTab === 'energy'
                  ? 'Potential U (teal dashed) and kinetic K (amber dashed) trade energy as the marble rolls, while total H (indigo) stays nearly flat.'
                  : 'Updates live as steps accumulate: coherent HMC arcs drop lag-1 autocorrelation close to zero.'}
              </p>
              <div className="viz-plot-host">
                {topTab === 'energy' && activeTraj && activeTraj.totalH.length > 1 ? (
                  <LineChartPlot
                    height={220}
                    xLabel="Leapfrog step ℓ"
                    yLabel="Energy"
                    vLines={[
                      {
                        x: Math.min(glideU, activeTraj.totalH.length - 1),
                        color: '#4f46e5',
                        dashed: true,
                      },
                    ]}
                    lines={[
                      {
                        x: energyAxis,
                        y: activeTraj.potentialU,
                        color: '#0f766e',
                        width: 1.7,
                        dashed: true,
                      },
                      {
                        x: energyAxis,
                        y: activeTraj.kineticK,
                        color: '#d97706',
                        width: 1.7,
                        dashed: true,
                      },
                      {
                        x: energyAxis,
                        y: activeTraj.totalH,
                        color: '#4f46e5',
                        width: 2.3,
                      },
                    ]}
                  />
                ) : (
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
                        width: 1.9,
                        dashed: true,
                      },
                      {
                        x: lagAxis,
                        y: hmcDiag.acfCurve0.slice(0, lagAxis.length),
                        color: '#0f766e',
                        width: 2.3,
                      },
                    ]}
                  />
                )}
              </div>
              <div className="viz-legend">
                {topTab === 'energy' ? (
                  <>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="solid" color="#4f46e5" />
                      Total <MathFormula tex="H = U+K" />
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="dashed" color="#0f766e" />
                      Potential <MathFormula tex="U" />
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="dashed" color="#d97706" />
                      Kinetic <MathFormula tex="K" />
                    </span>
                  </>
                ) : (
                  <>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="solid" color="#0f766e" />
                      HMC (ε={eps.toFixed(2)}, L={nLeap})
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="dashed" color="#d97706" />
                      Isotropic MH (4A ref.)
                    </span>
                  </>
                )}
              </div>
            </figure>
          </div>

          {/* Bottom Row: Curved Leapfrog Trajectory + Marginals (left) & Prediction / Live Trace (right) */}
          <div className="ws-grid-2 m1-bottom-row is-tall">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Posterior Surface <MathFormula tex="U(\boldsymbol{\theta})" /> &amp; Live
                  Marginals ({liveVisual.totalDraws} draws)
                </span>
                {activeTraj ? (
                  <span
                    className={`status-pill ${
                      !finishedFlight
                        ? 'is-warn'
                        : activeTraj.accepted
                          ? 'is-ok'
                          : 'is-bad'
                    }`}
                  >
                    {isKicking
                      ? 'Kick p₀…'
                      : isGliding
                        ? `Rolling ℓ=${glideU.toFixed(1)}/${maxKnot}`
                        : activeTraj.hitBoundary
                          ? 'Wall Hit ✗'
                          : `${
                              Number.isFinite(activeTraj.deltaH)
                                ? `ΔH=${activeTraj.deltaH >= 0 ? '+' : ''}${activeTraj.deltaH.toFixed(2)} · `
                                : ''
                            }${activeTraj.accepted ? 'Accept ✓' : 'Reject ✗'}`}
                  </span>
                ) : null}
              </div>
              <p className="viz-card-desc">
                Marble rolls over negative log-posterior{' '}
                <MathFormula tex="U(\boldsymbol{\theta}) = L + \text{prior}" /> leaving leapfrog
                arcs as marginals converge vs. pink Laplace.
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
                  highlightPoint={activeMarble}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: '#0f766e' }} />
                  Samples
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="arrow" color="#d97706" />
                  <MathFormula tex="\mathbf{p}_0" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color={trajColor} />
                  Arc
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
                  {rightTab === 'pred' ? (
                    `Input–Output Space: HMC Posterior Band (${Math.round(confidence * 100)}%)`
                  ) : (
                    <>
                      Live Trace (<MathFormula tex={p0Tex} />): HMC vs. MH · {liveVisual.stepCount}{' '}
                      steps
                    </>
                  )}
                </span>
                <div className="chip-group" role="group" aria-label="Right panel view">
                  <button
                    type="button"
                    className={rightTab === 'pred' ? 'chip-btn is-accent' : 'chip-btn'}
                    style={{ padding: '1px 7px', fontSize: 10.5 }}
                    onClick={() => setRightTab('pred')}
                  >
                    Prediction Band
                  </button>
                  <button
                    type="button"
                    className={rightTab === 'trace' ? 'chip-btn is-accent' : 'chip-btn'}
                    style={{ padding: '1px 7px', fontSize: 10.5 }}
                    onClick={() => setRightTab('trace')}
                  >
                    Live Trace
                  </button>
                </div>
              </div>
              <p className="viz-card-desc">
                {rightTab === 'pred'
                  ? 'Watch the live indigo curve flex smoothly in real time as the HMC marble glides across parameter space, weaving the exact teal band.'
                  : 'Grows rightward live: low-autocorrelation HMC (teal) mixes rapidly compared against sluggish MH drift (amber dashed).'}
              </p>
              <div className="viz-plot-host">
                {rightTab === 'pred' ? (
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
                        y: marbleCurve,
                        color: '#4f46e5',
                        width: 2.1,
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
                ) : (
                  <LineChartPlot
                    height={374}
                    xLabel="HMC Shot t"
                    yLabel={p0Sym}
                    xDomain={[0, Math.max(20, liveVisual.stepCount)]}
                    lines={[
                      {
                        x: mhTrace.x,
                        y: mhTrace.series[0] ?? [],
                        color: '#d97706',
                        width: 1.4,
                        dashed: true,
                        opacity: 0.78,
                      },
                      {
                        x: hmcTrace.x,
                        y: hmcTrace.series[0] ?? [],
                        color: '#0f766e',
                        width: 1.65,
                        opacity: 0.94,
                      },
                    ]}
                  />
                )}
              </div>
              <div className="viz-legend">
                {rightTab === 'pred' ? (
                  <>
                    <span className="viz-legend-item">
                      <span className="swatch-band" style={{ background: '#0f766e' }} />
                      HMC {Math.round(confidence * 100)}% band
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="solid" color="#4f46e5" />
                      Marble curve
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
                ) : (
                  <>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="solid" color="#0f766e" />
                      HMC walker 1
                    </span>
                    <span className="viz-legend-item">
                      <LegendSwatch kind="dashed" color="#d97706" />
                      MH walker 1 (4A ref.)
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
              setTopTab('energy');
              setRightTab('pred');
              setEps(0.07);
              setNLeap(10);
              setPriorStd(1.5);
              const [d0, d1] = defaultPriorMeanForModel('rational', 'raw', bounds);
              setPriorMu0(d0);
              setPriorMu1(d1);
              setSeed(31);
              setSpeed(1.0);
              setIsPlaying(false);
            }}
            selectId="m2-hmc-model"
          />

          <div className={isLocked ? 'sidebar-card is-locked' : 'sidebar-card'}>
            <div className="sidebar-card-title">
              <span>HMC Controls</span>
              {isLocked ? (
                <SidebarLockBadge />
              ) : (
                <button
                  type="button"
                  className="chip-btn"
                  style={{ textTransform: 'none', whiteSpace: 'nowrap' }}
                  onClick={() => setSeed((s) => s + 13)}
                  title="Re-run HMC with a fresh momentum stream"
                >
                  Resample
                </button>
              )}
            </div>

            <div className={isLocked ? 'sidebar-lock-group is-locked' : 'sidebar-lock-group'}>
              <div className="toggle-row">
                <span>Preset</span>
                <div className="chip-group">
                  {(
                    [
                      [0.07, 10, 'Tuned'],
                      [0.28, 10, 'Big ε'],
                      [0.07, 24, 'U-Turn'],
                    ] as const
                  ).map(([eVal, lVal, lbl]) => (
                    <button
                      key={lbl}
                      type="button"
                      className={
                        Math.abs(eps - eVal) < 0.01 && nLeap === lVal
                          ? 'chip-btn is-accent'
                          : 'chip-btn'
                      }
                      disabled={isLocked}
                      onClick={() => {
                        setEps(eVal);
                        setNLeap(lVal);
                      }}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              <label className={isLocked ? 'slider-row is-disabled' : 'slider-row'}>
                <span>
                  Step <MathFormula tex="\varepsilon" />
                </span>
                <input
                  type="range"
                  min={0.015}
                  max={0.34}
                  step={0.005}
                  disabled={isLocked}
                  value={eps}
                  onChange={(e) => setEps(Number(e.target.value))}
                />
                <span className="slider-val">{eps.toFixed(3)}</span>
              </label>

              <label className={isLocked ? 'slider-row is-disabled' : 'slider-row'}>
                <span>
                  Leapfrog <MathFormula tex="L" />
                </span>
                <input
                  type="range"
                  min={2}
                  max={24}
                  step={1}
                  disabled={isLocked}
                  value={nLeap}
                  onChange={(e) => setNLeap(Number(e.target.value))}
                />
                <span className="slider-val">{nLeap}</span>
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
