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
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  computePosteriorPredictionBand,
  createParallelTemperingStream,
  estimateInadequacyTemperature,
  extractContours,
  findBestFit,
  makeBootstrapDataset,
  runMcmc,
  samplePosteriorCostGrid,
} from '../../math';
import type { ParallelTemperingStream } from '../../math';
import { twoExponentialModel } from '../../models/catalog';
import {
  PriorControls,
  SidebarLockBadge,
  buildPriorCircle,
  clampPriorMean,
  defaultPriorMeanForModel,
} from './PriorControls';
import type { ParametricSharedProps } from './SubpageFimCurvature';

type TempStep = 1 | 2 | 3 | 4;
type TempMode = 'multimodal' | 'inadequacy';

const INITIAL_WARMUP_STEPS = 120;
const BATCH_ADD_STEPS = 250;

const STEP_META: Readonly<Record<TempStep, { readonly tex: string; readonly copy: ReactNode }>> = {
  1: {
    tex: String.raw`p_T(\boldsymbol{\theta}\mid\mathbf{y}) \propto \exp\!\Big(-\frac{L(\boldsymbol{\theta})}{T}\Big)\,p(\boldsymbol{\theta}), \qquad T = 1 \text{ (exact Bayes)},\; T \gg 1 \text{ (flat)}`,
    copy: (
      <>
        <strong>Why Flatten the Likelihood?</strong> Exact <MathFormula tex="T=1" /> sampling runs
        into two major failures: <strong>(1) trapping</strong>—steep barriers between multiple peaks
        trap local samplers in a single mode; and <strong>(2) overconfidence</strong>—when a model
        is misspecified, <MathFormula tex="T=1" /> collapses onto a tiny patch around the wrong
        curve. Raising <MathFormula tex="T > 1" /> scales <MathFormula tex="L(\boldsymbol{\theta})/T" />{' '}
        to lower barriers and widen valleys—used either as a <em>temporary bridge</em> keeping{' '}
        <MathFormula tex="T=1" /> exact (Step 2) or <em>kept deliberately</em> at{' '}
        <MathFormula tex="T^* > 1" /> for inadequacy (Steps 3–4).
      </>
    ),
  },
  2: {
    tex: String.raw`\alpha_{\mathrm{swap}} = \min\!\Big(1,\; \exp\!\big[(\beta_i - \beta_j)\big(L(\boldsymbol{\theta}_i) - L(\boldsymbol{\theta}_j)\big)\big]\Big), \qquad \beta_k = 1/T_k`,
    copy: (
      <>
        <strong>How Parallel Tempering Crosses Modes:</strong> When a posterior has separated
        islands (like Two-Exponential’s twin modes), a cold <MathFormula tex="T=1" /> chain gets
        trapped in one peak. Parallel Tempering runs coupled chains across a ladder{' '}
        <MathFormula tex="T_1=1 < T_2 < \dots < T_K" />: hot chains cross the barrier freely, and
        periodic Metropolis swaps pass those visits down to <MathFormula tex="T_1=1" /> while
        preserving exact detailed balance. <em>(Use ▶ Animate or ↺ Reset below to compare Cold-Only
        vs. PT marginals.)</em>
      </>
    ),
  },
  3: {
    tex: String.raw`f_{\mathrm{true}} \notin \mathcal{M} \;\Longrightarrow\; \chi^2_{\min} = 2L(\hat{\boldsymbol{\theta}}) \gg M - P \;\Longrightarrow\; T=1 \text{ Bayes collapses!}`,
    copy: (
      <>
        <strong>Why Exact Bayes Fails Under Misspecification:</strong> Standard{' '}
        <MathFormula tex="T=1" /> inference assumes <MathFormula tex="f_{\mathrm{true}} \in \mathcal{M}" />{' '}
        with independent noise <MathFormula tex="\sigma" />. When structural discrepancy is present,{' '}
        <MathFormula tex="\chi^2_{\min} \gg M - P" />, yet <MathFormula tex="T=1" /> Bayes still
        treats all <MathFormula tex="M" /> residuals as independent noise—collapsing into a
        razor-thin posterior around the wrong curve (the Large-<MathFormula tex="M" /> Trap).
      </>
    ),
  },
  4: {
    tex: String.raw`T_{\mathrm{dof}} = \max\!\Big(1,\,\frac{\chi^2_{\min}}{M-P}\Big), \qquad T^*_{\mathrm{Sethna}} = \max\!\Big(1,\,\frac{\chi^2_{\min}}{P}\Big)`,
    copy: (
      <>
        <strong>Inadequacy Temperature <MathFormula tex="T^*" />:</strong> Deliberately keeping{' '}
        <MathFormula tex="T > 1" /> down-weights the misspecified likelihood to widen uncertainty.{' '}
        <MathFormula tex="T_{\mathrm{dof}} = \chi^2_{\min}/(M-P)" /> rescales noise variance to
        match residual scatter (still shrinking as <MathFormula tex="1/\sqrt{M}" />);{' '}
        <a
          href="https://doi.org/10.1103/PhysRevLett.93.165501"
          target="_blank"
          rel="noreferrer"
          className="representation-link"
        >
          Frederiksen et al. (2004)
        </a>{' '}
        use <MathFormula tex="T^* = \chi^2_{\min}/P \propto M" />, canceling the{' '}
        <MathFormula tex="1/M" /> collapse so bands stay honest at large <MathFormula tex="M" />.{' '}
        <em>(Compare both presets or run ▶ Sweep T.)</em>
      </>
    ),
  },
};

function computeCurveCoverage(
  yTrue: readonly number[],
  lower: readonly number[],
  upper: readonly number[],
): number {
  let hit = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    if (yTrue[i]! >= lower[i]! && yTrue[i]! <= upper[i]!) hit += 1;
  }
  return hit / Math.max(yTrue.length, 1);
}

function buildArcPoints(
  a: readonly [number, number],
  b: readonly [number, number],
  bowSign: 1 | -1,
  tEnd = 1,
  steps = 18,
): (readonly [number, number])[] {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy);
  const bow = Math.min(0.45, Math.max(0.08, len * 0.18)) * bowSign;
  const nx = len > 1e-6 ? -dy / len : 0;
  const ny = len > 1e-6 ? dx / len : 0;
  const cx = 0.5 * (a[0] + b[0]) + nx * bow;
  const cy = 0.5 * (a[1] + b[1]) + ny * bow;
  const pts: (readonly [number, number])[] = [];
  const uMax = Math.max(0, Math.min(1, tEnd));
  for (let i = 0; i <= steps; i += 1) {
    const u = (uMax * i) / steps;
    const om = 1 - u;
    pts.push([
      om * om * a[0] + 2 * om * u * cx + u * u * b[0],
      om * om * a[1] + 2 * om * u * cy + u * u * b[1],
    ]);
  }
  return pts;
}

function evalArcPoint(
  a: readonly [number, number],
  b: readonly [number, number],
  bowSign: 1 | -1,
  u: number,
): readonly [number, number] {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy);
  const bow = Math.min(0.45, Math.max(0.08, len * 0.18)) * bowSign;
  const nx = len > 1e-6 ? -dy / len : 0;
  const ny = len > 1e-6 ? dx / len : 0;
  const cx = 0.5 * (a[0] + b[0]) + nx * bow;
  const cy = 0.5 * (a[1] + b[1]) + ny * bow;
  const clamped = Math.max(0, Math.min(1, u));
  const om = 1 - clamped;
  return [
    om * om * a[0] + 2 * om * clamped * cx + clamped * clamped * b[0],
    om * om * a[1] + 2 * om * clamped * cy + clamped * clamped * b[1],
  ];
}

function speedToRate(speed: number): number {
  return speed <= 2 ? 0.9 * speed : 1.8 + Math.pow(speed - 2, 1.65) * 0.9;
}

export function SubpageMcmcTempering({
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
  const [step, setStep] = useState<TempStep>(1);
  const [mode, setMode] = useState<TempMode>('multimodal');
  const [tMax, setTMax] = useState(64);
  const [priorStd, setPriorStd] = useState(2.2);
  const [priorMu0, setPriorMu0] = useState(
    () => defaultPriorMeanForModel(baseModel.id, paramMode, bounds)[0],
  );
  const [priorMu1, setPriorMu1] = useState(
    () => defaultPriorMeanForModel(baseModel.id, paramMode, bounds)[1],
  );
  const [seed, setSeed] = useState(41);

  // Mode 1 (Multimodal Parallel Tempering) unlimited live streaming state
  const [isPlayingSwaps, setIsPlayingSwaps] = useState(false);
  const [speed, setSpeed] = useState(1.0);
  const [swapPhase, setSwapPhase] = useState(0.72);
  const [ptVersion, setPtVersion] = useState(0);

  // Mode 2 (Inadequacy Temperature) controls & sweep animation
  const [nTrain, setNTrain] = useState(28);
  const [userTemp, setUserTemp] = useState(12.0);
  const [isSweepingT, setIsSweepingT] = useState(false);

  useEffect(() => {
    const [d0, d1] = defaultPriorMeanForModel(baseModel.id, paramMode, bounds);
    setPriorMu0(d0);
    setPriorMu1(d1);
    setPriorStd(paramMode === 'log' ? 1.8 : 2.2);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseModel.id, paramMode]);

  const [clampedMu0, clampedMu1] = clampPriorMean([priorMu0, priorMu1], bounds);
  const isLocked = isPlayingSwaps || isSweepingT;

  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';

  // MODE 1 STATIC LANDSCAPE & STREAM SETUP
  const ptSetup = useMemo(() => {
    const ds = makeBootstrapDataset(
      baseModel,
      'well-specified',
      10,
      baseModel.id === 'two-exponential' ? 0.36 * sigmaScale : sigmaScale,
      seed,
    );

    const priorMean: [number, number] = [clampedMu0, clampedMu1];
    const priorCircle = buildPriorCircle(priorMean, priorStd, 84);
    const mle = findBestFit(model, ds.tTrain, ds.yTrain, ds.sigmaTrain, bounds);

    let startPt: [number, number];
    if (baseModel.id === 'two-exponential') {
      const rawMode1: [number, number] = [
        twoExponentialModel.parameters[0]!.defaultValue,
        twoExponentialModel.parameters[1]!.defaultValue,
      ];
      startPt =
        paramMode === 'log'
          ? [Math.log(rawMode1[0]), Math.log(rawMode1[1])]
          : rawMode1;
    } else {
      startPt = mle.theta;
    }

    const postGrid = samplePosteriorCostGrid(
      model,
      bounds,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      priorMean,
      priorStd,
      58,
    );
    const contours = extractContours(postGrid, buildDefaultContourLevels(postGrid, 7));

    const ratio = Math.pow(Math.max(4, tMax), 1 / 3);
    const ladder = [1.0, Number(ratio.toFixed(1)), Number((ratio * ratio).toFixed(1)), tMax];

    return { ds, mle, priorMean, priorCircle, priorStd, startPt, postGrid, contours, ladder };
  }, [baseModel, model, paramMode, bounds, sigmaScale, clampedMu0, clampedMu1, priorStd, tMax, seed]);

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

  const ptStreamRef = useRef<ParallelTemperingStream | null>(null);
  const ptKeyRef = useRef<object | null>(null);
  const swapPhaseRef = useRef(0.72);
  const singleStepRef = useRef(false);

  if (ptKeyRef.current !== ptSetup || ptStreamRef.current === null) {
    const s = createParallelTemperingStream(
      model,
      ptSetup.ds.tTrain,
      ptSetup.ds.yTrain,
      ptSetup.ds.sigmaTrain,
      bounds,
      ptSetup.startPt,
      ptSetup.priorMean,
      ptSetup.priorStd,
      ptSetup.ladder,
      8,
      seed + 11,
    );
    s.advance(INITIAL_WARMUP_STEPS);
    ptStreamRef.current = s;
    ptKeyRef.current = ptSetup;
    swapPhaseRef.current = 0.72;
  }

  useEffect(() => {
    singleStepRef.current = false;
    setIsPlayingSwaps(false);
    setSwapPhase(0.72);
    setPtVersion((v) => v + 1);
  }, [ptSetup]);

  // Smooth 60 FPS unlimited PT streaming loop (also drives smooth single-step "Next →" animation)
  useRafLoop(isPlayingSwaps && mode === 'multimodal', (dt) => {
    const stream = ptStreamRef.current;
    if (!stream) return;

    if (singleStepRef.current) {
      const stepRate = 0.95 * Math.min(Math.max(speed, 0.5), 1.5);
      const nextPhase = swapPhaseRef.current + dt * stepRate;
      if (nextPhase >= 0.94) {
        swapPhaseRef.current = 0.94;
        setSwapPhase(0.94);
        singleStepRef.current = false;
        setIsPlayingSwaps(false);
        return;
      }
      swapPhaseRef.current = nextPhase;
      setSwapPhase(nextPhase);
      return;
    }

    const rate = speedToRate(speed);
    const nextTotal = swapPhaseRef.current + dt * rate;
    const wholeRounds = Math.min(10, Math.floor(nextTotal));
    const frac = nextTotal - Math.floor(nextTotal);

    if (wholeRounds > 0) {
      stream.advance(wholeRounds * 2);
      setPtVersion((v) => v + 1);
    }
    swapPhaseRef.current = frac;
    setSwapPhase(frac);
  });

  const handleTogglePtPlay = () => {
    if (isPlayingSwaps && !singleStepRef.current) {
      setIsPlayingSwaps(false);
      return;
    }
    singleStepRef.current = false;
    setIsPlayingSwaps(true);
  };

  const handlePtStepOnce = () => {
    ptStreamRef.current?.advance(2);
    singleStepRef.current = true;
    swapPhaseRef.current = 0;
    setSwapPhase(0);
    setPtVersion((v) => v + 1);
    setIsPlayingSwaps(true);
  };

  const handlePtAddBatch = () => {
    singleStepRef.current = false;
    ptStreamRef.current?.advance(BATCH_ADD_STEPS);
    swapPhaseRef.current = 0.72;
    setSwapPhase(0.72);
    setPtVersion((v) => v + 1);
  };

  const handlePtResetToZero = () => {
    singleStepRef.current = false;
    setIsPlayingSwaps(false);
    const fresh = createParallelTemperingStream(
      model,
      ptSetup.ds.tTrain,
      ptSetup.ds.yTrain,
      ptSetup.ds.sigmaTrain,
      bounds,
      ptSetup.startPt,
      ptSetup.priorMean,
      ptSetup.priorStd,
      ptSetup.ladder,
      8,
      seed + 11,
    );
    ptStreamRef.current = fresh;
    swapPhaseRef.current = 0.999;
    setSwapPhase(0);
    setPtVersion((v) => v + 1);
  };

  const ptState = useMemo(() => {
    void ptVersion;
    return ptStreamRef.current!.getState();
  }, [ptVersion]);

  // MODE 2 DATA: Model Inadequacy & Tempered Posterior T*
  const inadeqData = useMemo(() => {
    if (mode !== 'inadequacy') return null;

    const ds = makeBootstrapDataset(baseModel, 'misspecified', nTrain, sigmaScale, seed + 7);
    const priorMean: [number, number] = [clampedMu0, clampedMu1];
    const priorCircle = buildPriorCircle(priorMean, priorStd, 84);

    const opt = findBestFit(model, ds.tTrain, ds.yTrain, ds.sigmaTrain, bounds);
    const tDof = estimateInadequacyTemperature(
      model,
      opt.theta,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      'chi2-dof',
    );
    const tSethna = estimateInadequacyTemperature(
      model,
      opt.theta,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      'sethna',
    );
    const maxSliderT = Math.max(20, Math.ceil(tSethna * 1.6));
    const effTemp = Math.min(maxSliderT, Math.max(1.0, userTemp));

    const grid = samplePosteriorCostGrid(
      model,
      bounds,
      ds.tTrain,
      ds.yTrain,
      ds.sigmaTrain,
      priorMean,
      priorStd,
      54,
    );
    const contours = extractContours(grid, buildDefaultContourLevels(grid, 7));

    const coldMcmc = runMcmc({
      model,
      observationPoints: ds.tTrain,
      data: ds.yTrain,
      sigma: ds.sigmaTrain,
      bounds,
      startCenter: opt.theta,
      priorMean,
      priorStd,
      temperature: 1.0,
      sampler: 'ensemble',
      nWalkers: 10,
      nSteps: 260,
      stretchA: 2.0,
      seed: seed + 19,
    });

    const tempMcmc = runMcmc({
      model,
      observationPoints: ds.tTrain,
      data: ds.yTrain,
      sigma: ds.sigmaTrain,
      bounds,
      startCenter: opt.theta,
      priorMean,
      priorStd,
      temperature: effTemp,
      sampler: 'ensemble',
      nWalkers: 10,
      nSteps: 260,
      stretchA: 2.0,
      seed: seed + 29,
    });

    const coldBand = computePosteriorPredictionBand(model, coldMcmc.samplesFlat, ds.tGrid, confidence, 140);
    const tempBand = computePosteriorPredictionBand(model, tempMcmc.samplesFlat, ds.tGrid, confidence, 140);

    const refHighMcmc = runMcmc({
      model,
      observationPoints: ds.tTrain,
      data: ds.yTrain,
      sigma: ds.sigmaTrain,
      bounds,
      startCenter: opt.theta,
      priorMean,
      priorStd,
      temperature: tSethna,
      sampler: 'ensemble',
      nWalkers: 8,
      nSteps: 180,
      stretchA: 2.0,
      seed: seed + 37,
    });
    const refHighBand = computePosteriorPredictionBand(
      model,
      refHighMcmc.samplesFlat,
      ds.tGrid,
      confidence,
      100,
    );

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
    coldBand.lower.forEach(consider);
    coldBand.upper.forEach(consider);
    tempBand.lower.forEach(consider);
    tempBand.upper.forEach(consider);
    refHighBand.lower.forEach(consider);
    refHighBand.upper.forEach(consider);
    const pad = Math.max(0.08 * (yHi - yLo), 0.05);
    const sharedYDomain: readonly [number, number] = [yLo - pad, yHi + pad];

    const coldCov = computeCurveCoverage(ds.yTrueGrid, coldBand.lower, coldBand.upper);
    const tempCov = computeCurveCoverage(ds.yTrueGrid, tempBand.lower, tempBand.upper);

    return {
      ds,
      opt,
      priorCircle,
      tDof,
      tSethna,
      maxSliderT,
      effTemp,
      grid,
      contours,
      coldMcmc,
      tempMcmc,
      coldBand,
      tempBand,
      sharedYDomain,
      coldCov,
      tempCov,
    };
  }, [mode, baseModel, model, bounds, nTrain, sigmaScale, clampedMu0, clampedMu1, priorStd, seed, userTemp, confidence]);

  useEffect(() => {
    if (mode === 'inadequacy') setIsSweepingT(false);
  }, [mode, model.id, paramMode, nTrain]);

  // Mode 2 smooth T sweep animation
  useEffect(() => {
    if (!isSweepingT || mode !== 'inadequacy' || !inadeqData) return undefined;
    const targetMax = Math.max(inadeqData.tSethna * 1.25, 12);
    const timer = window.setInterval(() => {
      setUserTemp((prev) => {
        const next = prev + Math.max(0.8, targetMax / 24);
        if (next >= targetMax) {
          setIsSweepingT(false);
          return Number(inadeqData.tSethna.toFixed(1));
        }
        return Number(next.toFixed(1));
      });
    }, 180);
    return () => window.clearInterval(timer);
  }, [isSweepingT, mode, inadeqData]);

  const covTone = (cov: number) => {
    if (cov >= confidence - 0.14) return 'is-ok';
    if (cov >= confidence - 0.35) return 'is-warn';
    return 'is-bad';
  };

  const activeStep = STEP_META[step];

  // Mode 1 fluid phase interpolation
  const isFastMode = isPlayingSwaps && !singleStepRef.current && speed >= 5;
  const effPhase = isFastMode ? 0.68 : swapPhase;
  const isEvolving = effPhase < 0.34;
  const evolveProg = easeInOutCubic(Math.min(1, effPhase / 0.34));
  const exchangeProg = easeInOutCubic(Math.max(0, Math.min(1, (effPhase - 0.34) / 0.52)));

  const liveHotWalkers = useMemo(() => {
    if (!isEvolving) return ptState.hotWalkers;
    return ptState.hotWalkers.map((pt, i) => lerpPt(ptState.prevHotWalkers[i] ?? pt, pt, evolveProg));
  }, [ptState.hotWalkers, ptState.prevHotWalkers, isEvolving, evolveProg]);

  const liveColdWalkers = useMemo(() => {
    if (!isEvolving) return ptState.coldWalkers;
    return ptState.coldWalkers.map((pt, i) => lerpPt(ptState.prevColdWalkers[i] ?? pt, pt, evolveProg));
  }, [ptState.coldWalkers, ptState.prevColdWalkers, isEvolving, evolveProg]);

  const ptAnimScatter: ScatterLayer[] = [
    {
      points: ptState.ptHotCloud,
      color: '#f59e0b',
      radius: 2.0,
      opacity: 0.2,
    },
    {
      points: ptState.ptColdCloud,
      color: '#0f766e',
      radius: 2.45,
      opacity: 0.58,
    },
    {
      points: liveHotWalkers,
      color: '#d97706',
      radius: 3.6,
      opacity: 0.85,
    },
    {
      points: liveColdWalkers,
      color: '#4f46e5',
      radius: 3.8,
      opacity: 0.94,
    },
  ];

  const ptPolylines: PolylineLayer[] = [
    { points: ptSetup.priorCircle, color: '#356ba3', width: 1.45, dashArray: '2 3', opacity: 0.78 },
  ];
  const ptSwapArrows: ArrowLayer[] = [];
  const ptSwapMarkers: {
    readonly pt: readonly [number, number];
    readonly color: string;
    readonly shape?: 'circle' | 'square' | 'triangle';
    readonly opacity?: number;
  }[] = [];
  const ptRingMarkers: RingMarker[] = [];

  if (ptState.featuredSwap && !isEvolving) {
    const sw = ptState.featuredSwap;
    const swColor = sw.accepted ? '#059669' : '#e11d48';
    const arcOpacity = sw.accepted
      ? Math.max(0.28, 1 - exchangeProg * 0.5)
      : Math.max(0.05, 1 - exchangeProg * 0.92);

    ptPolylines.push(
      {
        points: buildArcPoints(sw.fromHot, sw.fromCold, 1, sw.accepted ? 1 : exchangeProg),
        color: swColor,
        width: 2.1,
        dashArray: sw.accepted ? undefined : '4 3',
        opacity: arcOpacity,
      },
      {
        points: buildArcPoints(sw.fromCold, sw.fromHot, -1, sw.accepted ? 1 : exchangeProg),
        color: swColor,
        width: 1.7,
        dashArray: '4 3',
        opacity: arcOpacity * 0.85,
      },
    );

    if (sw.accepted) {
      const hotToColdPt = evalArcPoint(sw.fromHot, sw.fromCold, 1, exchangeProg);
      const coldToHotPt = evalArcPoint(sw.fromCold, sw.fromHot, -1, exchangeProg);
      ptSwapMarkers.push(
        { pt: hotToColdPt, color: '#059669', shape: 'circle', opacity: 0.98 },
        { pt: coldToHotPt, color: '#d97706', shape: 'square', opacity: 0.95 },
      );
      if (exchangeProg > 0.65 && !isFastMode) {
        const landProg = (exchangeProg - 0.65) / 0.35;
        ptRingMarkers.push({
          pt: sw.fromCold,
          radiusPx: 6 + landProg * 15,
          color: '#059669',
          opacity: Math.max(0, 0.85 * (1 - landProg)),
          width: 1.9,
        });
      }
    }
  }

  const coldOnlyMarginals: MarginalHistogramConfig = {
    binsX: ptState.coldOnlyHistX,
    binsY: ptState.coldOnlyHistY,
    color: '#db2777',
  };

  const ptColdMarginals: MarginalHistogramConfig = {
    binsX: ptState.ptColdHistX,
    binsY: ptState.ptColdHistY,
    color: '#0f766e',
  };

  const ptModeUpper = ptState.rungModeUpper[0] ?? NaN;
  const fmtSplit = (frac: number) =>
    Number.isFinite(frac) ? `${Math.round(frac * 100)}% / ${Math.round((1 - frac) * 100)}%` : '—';

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top Row: Guided Derivation + Metrics (left) & Ladder Summary OR Parameter Clouds (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <h2>4D · Parallel Tempering &amp; Model Inadequacy (T*)</h2>

              <div className="m1-controls-bar is-stacked">
                <div className="chip-group" role="group" aria-label="Tempering derivation steps">
                  {(
                    [
                      [1, <>1. Role of <MathFormula tex="T" /></>, 'multimodal'],
                      [2, '2. Parallel Tempering', 'multimodal'],
                      [3, '3. Inadequacy Trap', 'inadequacy'],
                      [4, <>4. Temp. <MathFormula tex="T^*" /></>, 'inadequacy'],
                    ] as readonly (readonly [TempStep, ReactNode, TempMode])[]
                  ).map(([s, label, targetMode]) => (
                    <button
                      key={s}
                      type="button"
                      className={step === s ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => {
                        setStep(s);
                        setMode(targetMode);
                        setIsPlayingSwaps(false);
                        setIsSweepingT(false);
                      }}
                    >
                      {label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="chip-btn"
                    onClick={() => {
                      const next = (step === 4 ? 1 : step + 1) as TempStep;
                      setStep(next);
                      setMode(next <= 2 ? 'multimodal' : 'inadequacy');
                    }}
                    title="Advance step"
                  >
                    Step →
                  </button>
                </div>

                <div className="chip-group" role="group" aria-label="Tempering playback">
                  {mode === 'multimodal' ? (
                    <>
                      <button
                        type="button"
                        className={
                          isPlayingSwaps && !singleStepRef.current
                            ? 'chip-btn is-accent is-fixed-play'
                            : 'chip-btn is-fixed-play'
                        }
                        onClick={handleTogglePtPlay}
                        title="Stream unlimited replica-exchange swaps live"
                      >
                        {isPlayingSwaps && !singleStepRef.current ? '⏸ Pause' : '▶ Animate'}
                      </button>
                      <button
                        type="button"
                        className="chip-btn"
                        onClick={handlePtStepOnce}
                        title="Animate 1 replica-exchange swap round"
                      >
                        Next →
                      </button>
                      <button
                        type="button"
                        className="chip-btn"
                        onClick={handlePtAddBatch}
                        title={`Instantly draw +${BATCH_ADD_STEPS} steps without animation`}
                      >
                        +{BATCH_ADD_STEPS} Steps
                      </button>
                      <button
                        type="button"
                        className="chip-btn"
                        onClick={handlePtResetToZero}
                        title="Clear all samples back to step 0"
                      >
                        ↺ Reset
                      </button>
                      {!model.exchangeSymmetric ? (
                        <button
                          type="button"
                          className="chip-btn"
                          disabled={isLocked}
                          onClick={() => onSelectModel('two-exponential')}
                          title={
                            isLocked
                              ? 'Pause animation to switch model'
                              : 'Switch to Two-Exponential to see twin exchange-symmetry modes'
                          }
                        >
                          Load Two-Exp.
                        </button>
                      ) : null}
                    </>
                  ) : (
                    <>
                      <button
                        type="button"
                        className={isSweepingT ? 'chip-btn is-accent' : 'chip-btn'}
                        onClick={() => {
                          if (isSweepingT) {
                            setIsSweepingT(false);
                          } else {
                            setUserTemp(1.0);
                            setIsSweepingT(true);
                          }
                        }}
                        title="Sweep sampling temperature T from 1 up through T*"
                      >
                        {isSweepingT ? '⏸ Pause Sweep' : '▶ Sweep T'}
                      </button>
                      {inadeqData ? (
                        <>
                          <button
                            type="button"
                            className="chip-btn"
                            onClick={() => {
                              setIsSweepingT(false);
                              setUserTemp(Number(inadeqData.tDof.toFixed(1)));
                            }}
                            title="Set temperature to reduced chi-squared χ² / (M − P)"
                          >
                            Set T = χ²/dof ({inadeqData.tDof.toFixed(1)})
                          </button>
                          <button
                            type="button"
                            className="chip-btn is-accent"
                            onClick={() => {
                              setIsSweepingT(false);
                              setUserTemp(Number(inadeqData.tSethna.toFixed(1)));
                            }}
                            title="Set temperature to Sethna inadequacy temperature χ² / P"
                          >
                            Set T = T* ({inadeqData.tSethna.toFixed(1)})
                          </button>
                        </>
                      ) : null}
                    </>
                  )}
                </div>
              </div>

              <div className="m1-step-body">
                <div className="m1-eq-box">
                  <MathFormula tex={activeStep.tex} />
                </div>
                <p className="ws-subtitle">{activeStep.copy}</p>
              </div>

              {mode === 'multimodal' ? (
                <div className="metrics-strip">
                  <div className="metric-box">
                    <span className="metric-label">Steps / Draws</span>
                    <span className="metric-value">
                      {ptState.stepCount} / {ptState.totalColdDraws}
                    </span>
                  </div>
                  <div className="metric-box">
                    <span className="metric-label">Cold-Only Modes</span>
                    <span className="metric-value">{fmtSplit(ptState.coldOnlyModeUpper)}</span>
                  </div>
                  <div className="metric-box is-accent">
                    <span className="metric-label">PT (T=1) Modes</span>
                    <span className="metric-value">{fmtSplit(ptModeUpper)}</span>
                  </div>
                  <div className="metric-box">
                    <span className="metric-label">Avg Swap Rate</span>
                    <span className="metric-value">
                      {ptState.stepCount > 0
                        ? `${(
                            (ptState.swapRates.reduce((a, v) => a + v, 0) /
                              Math.max(ptState.swapRates.length, 1)) *
                            100
                          ).toFixed(0)}%`
                        : '—'}
                    </span>
                  </div>
                </div>
              ) : inadeqData ? (
                <div className="metrics-strip">
                  <div className="metric-box">
                    <span className="metric-label">
                      <MathFormula tex="\chi^2 / \mathrm{dof}" />
                    </span>
                    <span className="metric-value">{inadeqData.tDof.toFixed(1)}</span>
                  </div>
                  <div className="metric-box is-accent">
                    <span className="metric-label">
                      <MathFormula tex="T^* = \chi^2 / P" />
                    </span>
                    <span className="metric-value">{inadeqData.tSethna.toFixed(1)}</span>
                  </div>
                  <div className="metric-box">
                    <span className="metric-label">
                      Active <MathFormula tex="T" />
                    </span>
                    <span className="metric-value">{inadeqData.effTemp.toFixed(1)}</span>
                  </div>
                  <div className="metric-box">
                    <span className="metric-label">
                      <MathFormula tex="T=1 \to T" /> Cov.
                    </span>
                    <span className="metric-value">
                      {Math.round(inadeqData.coldCov * 100)}% →{' '}
                      {Math.round(inadeqData.tempCov * 100)}%
                    </span>
                  </div>
                </div>
              ) : null}
            </div>

            {/* Top-Right Card: Live Ladder Scorecard (Mode 1) OR Parameter Clouds T=1 vs T (Mode 2) */}
            {mode === 'multimodal' ? (
              <figure className="viz-card">
                <div className="viz-card-head">
                  <span className="viz-caption">
                    Live Replica-Exchange Ladder &amp; Mode Balance (Exact T = 1 Target)
                  </span>
                  <span
                    className={`status-pill ${
                      Number.isFinite(ptModeUpper) && Math.abs(ptModeUpper - 0.5) < 0.22
                        ? 'is-ok'
                        : 'is-warn'
                    }`}
                  >
                    {ptState.stepCount === 0
                      ? 'Cleared'
                      : model.exchangeSymmetric
                        ? Math.abs(ptModeUpper - 0.5) < 0.22
                          ? 'Both Modes Sampled ✓'
                          : 'Streaming…'
                        : 'Unimodal Model'}
                  </span>
                </div>
                <p className="viz-card-desc">
                  Hotter rungs melt energy barriers so walkers cross the symmetry fold; Metropolis
                  swaps pass states down to <MathFormula tex="T_1=1" /> without biasing the cold
                  posterior.
                </p>
                <div style={{ flex: 1, display: 'flex', alignItems: 'center', overflowX: 'auto' }}>
                  <table className="score-table" aria-label="Parallel tempering ladder diagnostics">
                    <thead>
                      <tr>
                        <th>Chain / Rung</th>
                        <th>Temp T</th>
                        <th>Swap → Next</th>
                        <th>Upper / Lower</th>
                        <th>Role</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>Cold-Only (No Swap)</td>
                        <td>1.0</td>
                        <td>—</td>
                        <td>{fmtSplit(ptState.coldOnlyModeUpper)}</td>
                        <td>
                          <span className="status-pill is-bad">Trapped</span>
                        </td>
                      </tr>
                      {ptState.temperatures.map((tempVal, idx) => {
                        const upFrac = ptState.rungModeUpper[idx] ?? NaN;
                        const swapRate =
                          idx < ptState.swapRates.length
                            ? ptState.stepCount > 0
                              ? `${Math.round(ptState.swapRates[idx]! * 100)}%`
                              : '—'
                            : 'Top rung';
                        return (
                          <tr
                            key={idx}
                            style={
                              idx === 0
                                ? { background: 'rgba(15, 118, 110, 0.07)', fontWeight: 600 }
                                : undefined
                            }
                          >
                            <td>PT Rung {idx + 1}</td>
                            <td>{tempVal.toFixed(1)}</td>
                            <td>{swapRate}</td>
                            <td>{fmtSplit(upFrac)}</td>
                            <td>
                              {idx === 0 ? (
                                <span className="status-pill is-ok">Exact Target</span>
                              ) : (
                                'Bridge'
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </figure>
            ) : inadeqData ? (
              <figure className="viz-card">
                <div className="viz-card-head">
                  <span className="viz-caption">
                    Posterior Surface <MathFormula tex="U(\boldsymbol{\theta})" />:{' '}
                    <MathFormula tex="T=1" /> vs.{' '}
                    <MathFormula tex={`T=${inadeqData.effTemp.toFixed(1)}`} />
                  </span>
                </div>
                <p className="viz-card-desc">
                  Background shows the <MathFormula tex="T=1" /> negative log-posterior{' '}
                  <MathFormula tex="U(\boldsymbol{\theta})" />; raising <MathFormula tex="T" />{' '}
                  inflates the teal cloud outward from the overconfident pink core.
                </p>
                <div className="viz-plot-host">
                  <CostLandscapePlot
                    costGrid={inadeqData.grid}
                    contours={inadeqData.contours}
                    bounds={bounds}
                    xLabel={p0Sym}
                    yLabel={p1Sym}
                    optimum={inadeqData.opt.theta}
                    showFold={Boolean(model.exchangeSymmetric)}
                    polylines={[
                      {
                        points: inadeqData.priorCircle,
                        color: '#356ba3',
                        width: 1.45,
                        dashArray: '2 3',
                        opacity: 0.8,
                      },
                    ]}
                    draggableMarker={draggablePriorMarker}
                    scatterLayers={[
                      {
                        points: inadeqData.tempMcmc.samplesFlat,
                        color: '#0f766e',
                        radius: 2.5,
                        opacity: 0.52,
                      },
                      {
                        points: inadeqData.coldMcmc.samplesFlat,
                        color: '#db2777',
                        radius: 2.3,
                        opacity: 0.72,
                      },
                    ]}
                  />
                </div>
                <div className="viz-legend">
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#db2777' }} />
                    <MathFormula tex="T=1" />
                  </span>
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#0f766e' }} />
                    <MathFormula tex={`T=${inadeqData.effTemp.toFixed(1)}`} />
                  </span>
                  <span className="viz-legend-item">
                    <span className="swatch-triangle" style={{ borderBottomColor: '#356ba3' }} />
                    <LegendSwatch kind="dotted" color="#356ba3" />
                    Prior (<MathFormula tex="1\sigma" />)
                  </span>
                </div>
              </figure>
            ) : null}
          </div>

          {/* Bottom Row */}
          {mode === 'multimodal' ? (
            <div className="ws-grid-2 m1-bottom-row is-tall">
              <figure className="viz-card">
                <div className="viz-card-head">
                  <span className="viz-caption">
                    1. Cold-Only on Posterior <MathFormula tex="U(\boldsymbol{\theta})" /> (
                    <MathFormula tex="T=1" /> Alone)
                  </span>
                </div>
                <p className="viz-card-desc">
                  Surface is negative log-posterior <MathFormula tex="U(\boldsymbol{\theta})" />.
                  Without hot swaps, walkers stay trapped on one side of{' '}
                  <MathFormula tex="\theta_1 = \theta_2" /> (one peak)!
                </p>
                <div className="viz-plot-host">
                  <CostLandscapePlot
                    costGrid={ptSetup.postGrid}
                    contours={ptSetup.contours}
                    bounds={bounds}
                    xLabel={p0Sym}
                    yLabel={p1Sym}
                    showFold={Boolean(model.exchangeSymmetric)}
                    marginals={coldOnlyMarginals}
                    polylines={[
                      {
                        points: ptSetup.priorCircle,
                        color: '#356ba3',
                        width: 1.45,
                        dashArray: '2 3',
                        opacity: 0.78,
                      },
                    ]}
                    draggableMarker={draggablePriorMarker}
                    secondaryMarkers={[{ pt: ptSetup.startPt, color: '#d97706', shape: 'square' }]}
                    scatterLayers={[
                      {
                        points: ptState.coldOnlyCloud,
                        color: '#db2777',
                        radius: 2.5,
                        opacity: 0.58,
                      },
                    ]}
                  />
                </div>
                <div className="viz-legend">
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#db2777' }} />
                    Cold-only <MathFormula tex="T=1" />
                  </span>
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#d97706' }} />
                    Init. mode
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
                    2. Parallel-Tempered on Posterior <MathFormula tex="U(\boldsymbol{\theta})" />{' '}
                    (Exact <MathFormula tex="T=1" />)
                  </span>
                  {ptState.featuredSwap ? (
                    <span
                      className={`status-pill ${
                        ptState.featuredSwap.accepted ? 'is-ok' : 'is-warn'
                      }`}
                    >
                      Step {ptState.stepCount} ·{' '}
                      {ptState.featuredSwap.accepted ? 'Swap Accepted ✓' : 'Swap Rejected'}
                    </span>
                  ) : null}
                </div>
                <p className="viz-card-desc">
                  Coupled to <MathFormula tex={`T_{\\max}=${tMax}`} />: swaps teleport states
                  across the fold, building symmetric twin-peaked marginals at exact{' '}
                  <MathFormula tex="T=1" />.
                </p>
                <div className="viz-plot-host">
                  <CostLandscapePlot
                    costGrid={ptSetup.postGrid}
                    contours={ptSetup.contours}
                    bounds={bounds}
                    xLabel={p0Sym}
                    yLabel={p1Sym}
                    showFold={Boolean(model.exchangeSymmetric)}
                    marginals={ptColdMarginals}
                    scatterLayers={ptAnimScatter}
                    polylines={ptPolylines}
                    arrows={ptSwapArrows}
                    ringMarkers={ptRingMarkers}
                    secondaryMarkers={ptSwapMarkers}
                    draggableMarker={draggablePriorMarker}
                  />
                </div>
                <div className="viz-legend">
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#0f766e' }} />
                    <MathFormula tex="T=1" />
                  </span>
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#d97706' }} />
                    Hot <MathFormula tex={`T=${tMax}`} />
                  </span>
                  <span className="viz-legend-item">
                    <LegendSwatch kind="solid" color="#059669" />
                    Swap
                  </span>
                  <span className="viz-legend-item">
                    <span className="swatch-triangle" style={{ borderBottomColor: '#356ba3' }} />
                    <LegendSwatch kind="dotted" color="#356ba3" />
                    Prior (<MathFormula tex="1\sigma" />)
                  </span>
                </div>
              </figure>
            </div>
          ) : inadeqData ? (
            <div className="ws-grid-2 m1-bottom-row is-tall">
              <figure className="viz-card">
                <div className="viz-card-head">
                  <span className="viz-caption">
                    1. Standard Bayes (T = 1 — Overconfident Under Misspecification)
                  </span>
                  <span className={`status-pill ${covTone(inadeqData.coldCov)}`}>
                    Cov. {Math.round(inadeqData.coldCov * 100)}%
                  </span>
                </div>
                <p className="viz-card-desc">
                  Exact <MathFormula tex="T=1" /> posterior assumes{' '}
                  <MathFormula tex="f_{\mathrm{true}} \in \mathcal{M}" />—producing a razor-thin
                  band that misses the true curve across most of <MathFormula tex="t" />.
                </p>
                <div className="viz-plot-host">
                  <PredictionBandPlot
                    xDomain={baseModel.inputDomain}
                    yDomain={inadeqData.sharedYDomain}
                    height={374}
                    bands={[
                      {
                        t: inadeqData.coldBand.tEval,
                        lower: inadeqData.coldBand.lower,
                        upper: inadeqData.coldBand.upper,
                        color: '#db2777',
                        opacity: 0.28,
                      },
                    ]}
                    curves={[
                      ...inadeqData.coldBand.sampleCurves.slice(0, 16).map((yVals) => ({
                        t: inadeqData.coldBand.tEval,
                        y: yVals,
                        color: '#db2777',
                        width: 0.85,
                        opacity: 0.22,
                      })),
                      {
                        t: inadeqData.ds.tGrid,
                        y: inadeqData.ds.yTrueGrid,
                        color: '#172b4d',
                        width: 1.9,
                        dashed: true,
                      },
                      {
                        t: inadeqData.coldBand.tEval,
                        y: inadeqData.coldBand.mean,
                        color: '#db2777',
                        width: 2.0,
                      },
                    ]}
                    points={[
                      {
                        t: inadeqData.ds.tTrain,
                        y: inadeqData.ds.yTrain,
                        color: '#c2410c',
                        radius: 2.8,
                        opacity: 0.85,
                      },
                    ]}
                  />
                </div>
                <div className="viz-legend">
                  <span className="viz-legend-item">
                    <span className="swatch-band" style={{ background: '#db2777' }} />
                    Standard <MathFormula tex="T=1" /> band
                  </span>
                  <span className="viz-legend-item">
                    <LegendSwatch kind="dashed" color="#172b4d" />
                    True curve
                  </span>
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#c2410c' }} />
                    Data
                  </span>
                </div>
              </figure>

              <figure className="viz-card">
                <div className="viz-card-head">
                  <span className="viz-caption">
                    2. Tempered Posterior (T = {inadeqData.effTemp.toFixed(1)} — Same Vertical
                    Scale)
                  </span>
                  <span className={`status-pill ${covTone(inadeqData.tempCov)}`}>
                    Cov. {Math.round(inadeqData.tempCov * 100)}%
                  </span>
                </div>
                <p className="viz-card-desc">
                  Flattening <MathFormula tex="L(\boldsymbol{\theta})/T" /> widens parameter and
                  prediction uncertainty on the exact same vertical scale—rescuing honest coverage!
                </p>
                <div className="viz-plot-host">
                  <PredictionBandPlot
                    xDomain={baseModel.inputDomain}
                    yDomain={inadeqData.sharedYDomain}
                    height={374}
                    bands={[
                      {
                        t: inadeqData.tempBand.tEval,
                        lower: inadeqData.tempBand.lower,
                        upper: inadeqData.tempBand.upper,
                        color: '#0f766e',
                        opacity: 0.28,
                      },
                    ]}
                    curves={[
                      ...inadeqData.tempBand.sampleCurves.slice(0, 16).map((yVals) => ({
                        t: inadeqData.tempBand.tEval,
                        y: yVals,
                        color: '#0f766e',
                        width: 0.85,
                        opacity: 0.22,
                      })),
                      {
                        t: inadeqData.ds.tGrid,
                        y: inadeqData.ds.yTrueGrid,
                        color: '#172b4d',
                        width: 1.9,
                        dashed: true,
                      },
                      {
                        t: inadeqData.tempBand.tEval,
                        y: inadeqData.tempBand.mean,
                        color: '#0f766e',
                        width: 2.0,
                      },
                    ]}
                    points={[
                      {
                        t: inadeqData.ds.tTrain,
                        y: inadeqData.ds.yTrain,
                        color: '#c2410c',
                        radius: 2.8,
                        opacity: 0.85,
                      },
                    ]}
                  />
                </div>
                <div className="viz-legend">
                  <span className="viz-legend-item">
                    <span className="swatch-band" style={{ background: '#0f766e' }} />
                    Tempered <MathFormula tex={`T=${inadeqData.effTemp.toFixed(1)}`} /> band
                  </span>
                  <span className="viz-legend-item">
                    <LegendSwatch kind="dashed" color="#172b4d" />
                    True curve
                  </span>
                  <span className="viz-legend-item">
                    <span className="swatch-dot" style={{ background: '#c2410c' }} />
                    Data
                  </span>
                </div>
              </figure>
            </div>
          ) : null}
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
              setMode('multimodal');
              setTMax(64);
              setNTrain(28);
              setUserTemp(12.0);
              setPriorStd(2.2);
              const [d0, d1] = defaultPriorMeanForModel('rational', 'raw', bounds);
              setPriorMu0(d0);
              setPriorMu1(d1);
              setSeed(41);
              setSpeed(1.0);
              setIsPlayingSwaps(false);
              setIsSweepingT(false);
            }}
            selectId="m2-temp-model"
          />

          <div className={isLocked ? 'sidebar-card is-locked' : 'sidebar-card'}>
            <div className="sidebar-card-title">
              <span>Tempering Controls</span>
              {isLocked ? (
                <SidebarLockBadge />
              ) : (
                <button
                  type="button"
                  className="chip-btn"
                  style={{ textTransform: 'none', whiteSpace: 'nowrap' }}
                  onClick={() => setSeed((s) => s + 13)}
                  title="Run with a fresh synthetic dataset and Markov chains"
                >
                  Resample
                </button>
              )}
            </div>

            <div className={isLocked ? 'sidebar-lock-group is-locked' : 'sidebar-lock-group'}>
              <div className="toggle-row">
                <span>Focus</span>
                <div className="chip-group">
                  <button
                    type="button"
                    className={mode === 'multimodal' ? 'chip-btn is-accent' : 'chip-btn'}
                    disabled={isLocked}
                    onClick={() => {
                      setMode('multimodal');
                      setStep(2);
                      setIsSweepingT(false);
                    }}
                  >
                    Twin Modes
                  </button>
                  <button
                    type="button"
                    className={mode === 'inadequacy' ? 'chip-btn is-accent' : 'chip-btn'}
                    disabled={isLocked}
                    onClick={() => {
                      setMode('inadequacy');
                      setStep(4);
                      setIsPlayingSwaps(false);
                    }}
                  >
                    Inadequacy T*
                  </button>
                </div>
              </div>

              {mode === 'multimodal' ? (
                <label className={isLocked ? 'slider-row is-disabled' : 'slider-row'}>
                  <span>
                    Top <MathFormula tex="T_{\max}" />
                  </span>
                  <input
                    type="range"
                    min={8}
                    max={128}
                    step={8}
                    disabled={isLocked}
                    value={tMax}
                    onChange={(e) => setTMax(Number(e.target.value))}
                  />
                  <span className="slider-val">{tMax}</span>
                </label>
              ) : (
                <>
                  <label className={isLocked ? 'slider-row is-disabled' : 'slider-row'}>
                    <span>
                      Temp. <MathFormula tex="T" />
                    </span>
                    <input
                      type="range"
                      min={1}
                      max={inadeqData?.maxSliderT ?? 60}
                      step={0.5}
                      disabled={isLocked}
                      value={inadeqData?.effTemp ?? userTemp}
                      onChange={(e) => {
                        setIsSweepingT(false);
                        setUserTemp(Number(e.target.value));
                      }}
                    />
                    <span className="slider-val">
                      {(inadeqData?.effTemp ?? userTemp).toFixed(1)}
                    </span>
                  </label>

                  <label className={isLocked ? 'slider-row is-disabled' : 'slider-row'}>
                    <span>
                      Data size <MathFormula tex="M" />
                    </span>
                    <input
                      type="range"
                      min={16}
                      max={48}
                      step={4}
                      disabled={isLocked}
                      value={nTrain}
                      onChange={(e) => setNTrain(Number(e.target.value))}
                    />
                    <span className="slider-val">{nTrain}</span>
                  </label>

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
                </>
              )}

              <PriorControls
                bounds={bounds}
                priorStd={priorStd}
                priorMu0={clampedMu0}
                priorMu1={clampedMu1}
                onSetPriorStd={setPriorStd}
                onSetPriorMu0={setPriorMu0}
                onSetPriorMu1={setPriorMu1}
                onPinToBestFit={() => {
                  const target =
                    mode === 'inadequacy' && inadeqData ? inadeqData.opt.theta : ptSetup.mle.theta;
                  setPriorMu0(Number(target[0].toFixed(2)));
                  setPriorMu1(Number(target[1].toFixed(2)));
                }}
                minSigma={0.35}
                maxSigma={3.2}
                disabled={isLocked}
              />
            </div>

            {mode === 'multimodal' ? (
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
            ) : null}
          </div>
        </aside>
      </div>
    </section>
  );
}
