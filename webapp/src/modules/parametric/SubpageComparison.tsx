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
  ScatterLayer,
} from '../../components/views/CostLandscapePlot';
import { PredictionBandPlot } from '../../components/views/PredictionBandPlot';
import type { BandLayer, CurveLayer, IntervalMarker } from '../../components/views/PredictionBandPlot';
import {
  buildDefaultContourLevels,
  chainContourSegments,
  computeDeltaMethodBand,
  computeFimAnalysis,
  computeFimEllipse,
  computeLaplaceApproximation,
  computeParameterProfile,
  computePosteriorPredictionBand,
  computePredictionProfile,
  extractContours,
  findBestFit,
  makeBootstrapDataset,
  normalQuantile,
  predict,
  quantileSorted,
  runBootstrap,
  runMcmc,
  runParallelTempering,
  sampleCostGrid,
  wilksThreshold,
} from '../../math';
import { twoExponentialModel } from '../../models/catalog';
import {
  PriorControls,
  buildPriorCircle,
  clampPriorMean,
  defaultPriorMeanForModel,
} from './PriorControls';
import {
  buildGaussianMarginal,
  buildProfileMarginal,
  buildSampleKdeMarginal,
} from './marginalUtils';
import type { ParametricSharedProps } from './SubpageFimCurvature';

type CompareStep = 1 | 2 | 3 | 4;
type MethodId = 'fim' | 'laplace' | 'profile' | 'bootstrap' | 'mcmc';
type McmcMode = 'hmc' | 'pt';

const METHOD_COLORS: Readonly<Record<MethodId, string>> = {
  fim: '#db2777',
  laplace: '#7c3aed',
  profile: '#0f766e',
  bootstrap: '#d97706',
  mcmc: '#2563eb',
};

const METHOD_LABELS: Readonly<Record<MethodId, string>> = {
  fim: 'FIM / Delta',
  laplace: 'Laplace',
  profile: 'Profile',
  bootstrap: 'Bootstrap',
  mcmc: 'MCMC',
};

const STEP_META: Readonly<Record<CompareStep, { readonly tex: string; readonly copy: ReactNode }>> = {
  1: {
    tex: String.raw`\text{Linear } f,\;\sigma_0 \to \infty \;\Longrightarrow\; \text{FIM} \equiv \text{Laplace} \equiv \text{Profile} \equiv \text{Bootstrap} \equiv \text{MCMC}`,
    copy: (
      <>
        <strong>Agreement in the Linear Limit:</strong> When the model is linear in{' '}
        <MathFormula tex="\boldsymbol{\theta}" /> with Gaussian noise and a weak prior, the
        negative log-likelihood <MathFormula tex="L(\boldsymbol{\theta})" /> is an exact quadratic
        bowl. Local curvature (FIM &amp; Laplace), exact contours (Profile), empirical refits
        (Bootstrap), and posterior draws (MCMC) all collapse onto the same ellipse and prediction
        band.
      </>
    ),
  },
  2: {
    tex: String.raw`\Delta L(\boldsymbol{\theta}) = \tfrac{1}{2}\Delta\boldsymbol{\theta}^T\mathcal{I}\Delta\boldsymbol{\theta} + \mathcal{O}(\|\Delta\boldsymbol{\theta}\|^3) \;\Longrightarrow\; \text{curved valleys break ellipses}`,
    copy: (
      <>
        <strong>Nonlinearity &amp; Asymmetric Tails:</strong> On curved models like{' '}
        <em>Rational</em> (especially at higher <MathFormula tex="\sigma\times" />), exact loss
        contours bend into bananas or open canyons. FIM and Laplace remain symmetric ellipsoids
        that can underestimate one tail or cross physical boundaries, whereas Profile Likelihood,
        Bootstrap, and MCMC follow the true nonlinear valley.
      </>
    ),
  },
  3: {
    tex: String.raw`\underbrace{\text{FIM, Profile, Bootstrap}}_{\text{likelihood only } L(\boldsymbol{\theta})} \quad\text{vs.}\quad \underbrace{\text{Laplace, MCMC}}_{U(\boldsymbol{\theta}) = L(\boldsymbol{\theta}) + \tfrac{1}{2\sigma_0^2}\|\boldsymbol{\theta}-\boldsymbol{\mu}_0\|^2}`,
    copy: (
      <>
        <strong>Frequentist Likelihood vs. Bayesian Priors:</strong> Tightening the prior width{' '}
        <MathFormula tex="\sigma_0" /> pulls Bayesian methods (Laplace &amp; MCMC) toward{' '}
        <MathFormula tex="\boldsymbol{\mu}_0" /> and stabilizes sloppy directions, while
        frequentist methods (FIM, Profile, Bootstrap) ignore priors completely. Comparing them side
        by side shows how much of your uncertainty comes from data versus prior beliefs.
      </>
    ),
  },
  4: {
    tex: String.raw`\text{Multimodal } p(\boldsymbol{\theta}\mid\mathbf{y}) \;\Longrightarrow\; \text{local methods see 1 peak; Parallel Tempering visits all}`,
    copy: (
      <>
        <strong>Multimodality &amp; Method Selection:</strong> On <em>Two-Exponential</em>, twin
        exchange-symmetry peaks sit across <MathFormula tex="\theta_1 = \theta_2" />. FIM, Laplace,
        local Profiles, and unimodal HMC explore only one peak—whereas Parallel Tempering (PT)
        bridges the barrier to recover both modes, even though both predict the same physical curve!
      </>
    ),
  },
};

function fmtVal(v: number): string {
  if (!Number.isFinite(v)) return '—';
  const abs = Math.abs(v);
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

function fmtInterval(lo: number | null, hi: number | null): string {
  const loStr = lo === null || !Number.isFinite(lo) ? '−∞' : fmtVal(lo);
  const hiStr = hi === null || !Number.isFinite(hi) ? '+∞' : fmtVal(hi);
  return `[${loStr}, ${hiStr}]`;
}

function intervalAtPoint(
  vals: readonly number[],
  confidence: number,
): readonly [number, number] {
  const clean = vals.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (clean.length === 0) return [NaN, NaN];
  const alpha = 1 - confidence;
  return [quantileSorted(clean, 0.5 * alpha), quantileSorted(clean, 1 - 0.5 * alpha)];
}

export function SubpageComparison({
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
  const [step, setStep] = useState<CompareStep>(1);
  const [seed, setSeed] = useState(29);
  const [priorStd, setPriorStd] = useState(2.5);
  const [priorMu0, setPriorMu0] = useState(
    () => defaultPriorMeanForModel(baseModel.id, paramMode, bounds)[0],
  );
  const [priorMu1, setPriorMu1] = useState(
    () => defaultPriorMeanForModel(baseModel.id, paramMode, bounds)[1],
  );
  const [mcmcMode, setMcmcMode] = useState<McmcMode>('hmc');
  const [tStarFrac, setTStarFrac] = useState(0.76);
  const [visible, setVisible] = useState<Readonly<Record<MethodId, boolean>>>({
    fim: true,
    laplace: true,
    profile: true,
    bootstrap: true,
    mcmc: true,
  });

  useEffect(() => {
    const [d0, d1] = defaultPriorMeanForModel(baseModel.id, paramMode, bounds);
    setPriorMu0(d0);
    setPriorMu1(d1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseModel.id, paramMode]);

  const [clampedMu0, clampedMu1] = clampPriorMean([priorMu0, priorMu1], bounds);

  const p0Sym = model.parameters[0]?.symbol ?? 'θ₁';
  const p1Sym = model.parameters[1]?.symbol ?? 'θ₂';
  const p0Tex = model.parameters[0]?.latex ?? String.raw`\theta_1`;
  const p1Tex = model.parameters[1]?.latex ?? String.raw`\theta_2`;
  const [domLo, domHi] = baseModel.inputDomain;
  const clampedTStar = domLo + Math.max(0.02, Math.min(0.98, tStarFrac)) * (domHi - domLo);

  const toggleMethod = (id: MethodId) => {
    setVisible((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  // Stage 1A memo: frequentist dataset, MLE, cost grid, FIM/Delta, Profile, and Bootstrap (unaffected by prior!)
  const freqCore = useMemo(() => {
    const nTrain = 16;
    const effSigmaScale =
      baseModel.id === 'two-exponential' ? 0.52 * sigmaScale : sigmaScale;
    const ds = makeBootstrapDataset(baseModel, 'well-specified', nTrain, effSigmaScale, seed);
    const obsT = ds.tTrain;
    const obsY = ds.yTrain;
    const sigma = ds.sigmaTrain;
    const sigmaNom = sigma[0] ?? 0.1;

    // Evaluation grid across the full model input domain
    const nEval = 65;
    const tEval = Array.from(
      { length: nEval },
      (_, i) => domLo + ((domHi - domLo) * i) / (nEval - 1),
    );

    const opt = findBestFit(model, obsT, obsY, sigma, bounds);
    const thetaHat = opt.theta;
    const z = normalQuantile(0.5 + 0.5 * confidence);
    const dL1 = wilksThreshold(confidence);

    // Cost landscape + exact 1-D marginal projection contour ΔL = 0.5 * χ²_{1,α}
    const costGrid = sampleCostGrid(model, bounds, obsT, obsY, sigma, 64);
    const bgContours = extractContours(costGrid, buildDefaultContourLevels(costGrid, 7));
    const refMinCost = Math.min(opt.cost, costGrid.minCost);
    const exactContourLevel = extractContours(costGrid, [refMinCost + dL1])[0];
    const exactProfileLoops = exactContourLevel
      ? chainContourSegments(exactContourLevel.segments)
      : [];

    // 1A/1B: Local FIM & Delta Method
    const fim = computeFimAnalysis(model, thetaHat, obsT, sigma);
    const fimEllipse = computeFimEllipse(thetaHat, fim.fim, dL1, 110);
    const deltaBand = computeDeltaMethodBand(
      model,
      thetaHat,
      fim.covariance,
      tEval,
      sigmaNom,
      confidence,
    );
    const fimCi0: readonly [number, number] = [
      thetaHat[0] - z * fim.marginalStd[0],
      thetaHat[0] + z * fim.marginalStd[0],
    ];
    const fimCi1: readonly [number, number] = [
      thetaHat[1] - z * fim.marginalStd[1],
      thetaHat[1] + z * fim.marginalStd[1],
    ];

    // 2A: Exact Parameter Profiles along both axes
    const prof0 = computeParameterProfile(
      model,
      0,
      thetaHat,
      obsT,
      obsY,
      sigma,
      bounds,
      confidence,
      51,
    );
    const prof1 = computeParameterProfile(
      model,
      1,
      thetaHat,
      obsT,
      obsY,
      sigma,
      bounds,
      confidence,
      51,
    );

    // 3A: Parametric Bootstrap Ensemble
    const boot = runBootstrap(
      model,
      obsT,
      obsY,
      sigma,
      bounds,
      'parametric',
      120,
      tEval,
      seed + 101,
      1 - confidence,
    );

    const thin = (pts: readonly (readonly [number, number])[], maxN: number) => {
      if (pts.length <= maxN) return pts;
      const stride = pts.length / maxN;
      return Array.from({ length: maxN }, (_, i) => pts[Math.floor(i * stride)]!);
    };

    const mleCurve = predict(model, thetaHat, tEval);

    return {
      ds,
      obsT,
      obsY,
      sigma,
      sigmaNom,
      tEval,
      opt,
      thetaHat,
      z,
      dL1,
      mleCurve,
      costGrid,
      bgContours,
      exactProfileLoops,
      fim,
      fimEllipse,
      deltaBand,
      fimCi0,
      fimCi1,
      prof0,
      prof1,
      boot,
      bootCloud: thin(boot.samples, 120),
    };
  }, [baseModel, model, bounds, sigmaScale, confidence, seed, domLo, domHi]);

  // Stage 1B memo: Bayesian methods (Laplace + MCMC/PT + Prior 1σ circle) so dragging μ₀ stays instant!
  const bayesCore = useMemo(() => {
    const { obsT, obsY, sigma, sigmaNom, tEval, thetaHat, z, dL1 } = freqCore;
    const priorMean: [number, number] = [clampedMu0, clampedMu1];
    const priorCircle = buildPriorCircle(priorMean, priorStd, 84);

    // 1C: Laplace Approximation (local Gaussian posterior)
    const laplace = computeLaplaceApproximation(
      model,
      obsT,
      obsY,
      sigma,
      bounds,
      priorMean,
      priorStd,
      thetaHat,
    );
    const laplaceEllipse = computeFimEllipse(
      laplace.thetaMap,
      laplace.posteriorPrecision,
      dL1,
      110,
    );
    const laplaceBand = computeDeltaMethodBand(
      model,
      laplace.thetaMap,
      laplace.posteriorCov,
      tEval,
      sigmaNom,
      confidence,
    );
    const laplaceCi0: readonly [number, number] = [
      laplace.thetaMap[0] - z * laplace.marginalStd[0],
      laplace.thetaMap[0] + z * laplace.marginalStd[0],
    ];
    const laplaceCi1: readonly [number, number] = [
      laplace.thetaMap[1] - z * laplace.marginalStd[1],
      laplace.thetaMap[1] + z * laplace.marginalStd[1],
    ];
    const priorShift = Math.hypot(
      laplace.thetaMap[0] - thetaHat[0],
      laplace.thetaMap[1] - thetaHat[1],
    );

    // 4A-4D: Exact Bayesian Posterior Sampling (HMC or Parallel Tempering)
    let mcmcSamples: readonly (readonly [number, number])[];
    let mcmcModeUpper = NaN;
    if (mcmcMode === 'pt') {
      const startPt: [number, number] =
        baseModel.id === 'two-exponential'
          ? paramMode === 'log'
            ? [
                Math.log(twoExponentialModel.parameters[0]!.defaultValue),
                Math.log(twoExponentialModel.parameters[1]!.defaultValue),
              ]
            : [
                twoExponentialModel.parameters[0]!.defaultValue,
                twoExponentialModel.parameters[1]!.defaultValue,
              ]
          : thetaHat;
      const pt = runParallelTempering(
        model,
        obsT,
        obsY,
        sigma,
        bounds,
        startPt,
        priorMean,
        priorStd,
        [1, 4, 16, 64],
        220,
        8,
        seed + 202,
        true,
      );
      mcmcSamples = pt.samplesByTemp[0] ?? [];
      mcmcModeUpper = pt.modeFractionUpper;
    } else {
      const run = runMcmc({
        model,
        observationPoints: obsT,
        data: obsY,
        sigma,
        bounds,
        startCenter: laplace.thetaMap,
        priorMean,
        priorStd,
        sampler: 'hmc',
        nWalkers: 6,
        nSteps: 140,
        seed: seed + 202,
      });
      mcmcSamples = run.samplesFlat;
      if (mcmcSamples.length > 0) {
        let up = 0;
        for (const p of mcmcSamples) {
          if (p[0] < p[1]) up += 1;
        }
        mcmcModeUpper = up / mcmcSamples.length;
      }
    }

    const mcmcCi0 = intervalAtPoint(
      mcmcSamples.map((p) => p[0]),
      confidence,
    );
    const mcmcCi1 = intervalAtPoint(
      mcmcSamples.map((p) => p[1]),
      confidence,
    );
    const mcmcBand = computePosteriorPredictionBand(model, mcmcSamples, tEval, confidence, 140);

    const thin = (pts: readonly (readonly [number, number])[], maxN: number) => {
      if (pts.length <= maxN) return pts;
      const stride = pts.length / maxN;
      return Array.from({ length: maxN }, (_, i) => pts[Math.floor(i * stride)]!);
    };

    return {
      priorMean,
      priorCircle,
      laplace,
      laplaceEllipse,
      laplaceBand,
      laplaceCi0,
      laplaceCi1,
      priorShift,
      mcmcSamples,
      mcmcCloud: thin(mcmcSamples, 260),
      mcmcCi0,
      mcmcCi1,
      mcmcBand,
      mcmcModeUpper,
    };
  }, [freqCore, baseModel.id, model, paramMode, bounds, clampedMu0, clampedMu1, priorStd, mcmcMode, confidence, seed]);

  const core = useMemo(() => ({ ...freqCore, ...bayesCore }), [freqCore, bayesCore]);

  // Split marginal curve computation so dragging μ₀ only updates Bayesian marginals (Laplace & MCMC)
  const freqMarginals = useMemo(
    () => ({
      fimX: buildGaussianMarginal(freqCore.thetaHat[0], freqCore.fim.marginalStd[0], bounds[0]),
      fimY: buildGaussianMarginal(freqCore.thetaHat[1], freqCore.fim.marginalStd[1], bounds[1]),
      profileX: buildProfileMarginal(freqCore.prof0),
      profileY: buildProfileMarginal(freqCore.prof1),
      bootX: buildSampleKdeMarginal(
        freqCore.boot.samples.map((p) => p[0]),
        bounds[0],
      ),
      bootY: buildSampleKdeMarginal(
        freqCore.boot.samples.map((p) => p[1]),
        bounds[1],
      ),
    }),
    [freqCore, bounds],
  );

  const bayesMarginals = useMemo(
    () => ({
      laplaceX: buildGaussianMarginal(
        bayesCore.laplace.thetaMap[0],
        bayesCore.laplace.marginalStd[0],
        bounds[0],
      ),
      laplaceY: buildGaussianMarginal(
        bayesCore.laplace.thetaMap[1],
        bayesCore.laplace.marginalStd[1],
        bounds[1],
      ),
      mcmcX: buildSampleKdeMarginal(
        bayesCore.mcmcSamples.map((p) => p[0]),
        bounds[0],
      ),
      mcmcY: buildSampleKdeMarginal(
        bayesCore.mcmcSamples.map((p) => p[1]),
        bounds[1],
      ),
    }),
    [bayesCore, bounds],
  );

  const marginalCurves = useMemo<MarginalCurvesConfig>(() => {
    const curvesX: MarginalCurveSeries[] = [];
    const curvesY: MarginalCurveSeries[] = [];
    if (visible.mcmc) {
      curvesX.push({
        id: 'mcmc',
        points: bayesMarginals.mcmcX,
        color: METHOD_COLORS.mcmc,
        width: 1.65,
        fillOpacity: 0.14,
      });
      curvesY.push({
        id: 'mcmc',
        points: bayesMarginals.mcmcY,
        color: METHOD_COLORS.mcmc,
        width: 1.65,
        fillOpacity: 0.14,
      });
    }
    if (visible.bootstrap) {
      curvesX.push({
        id: 'bootstrap',
        points: freqMarginals.bootX,
        color: METHOD_COLORS.bootstrap,
        width: 1.5,
        fillOpacity: 0.08,
      });
      curvesY.push({
        id: 'bootstrap',
        points: freqMarginals.bootY,
        color: METHOD_COLORS.bootstrap,
        width: 1.5,
        fillOpacity: 0.08,
      });
    }
    if (visible.profile) {
      curvesX.push({
        id: 'profile',
        points: freqMarginals.profileX,
        color: METHOD_COLORS.profile,
        width: 1.75,
      });
      curvesY.push({
        id: 'profile',
        points: freqMarginals.profileY,
        color: METHOD_COLORS.profile,
        width: 1.75,
      });
    }
    if (visible.fim) {
      curvesX.push({
        id: 'fim',
        points: freqMarginals.fimX,
        color: METHOD_COLORS.fim,
        width: 1.6,
      });
      curvesY.push({
        id: 'fim',
        points: freqMarginals.fimY,
        color: METHOD_COLORS.fim,
        width: 1.6,
      });
    }
    if (visible.laplace) {
      curvesX.push({
        id: 'laplace',
        points: bayesMarginals.laplaceX,
        color: METHOD_COLORS.laplace,
        width: 1.65,
        dashArray: '5 3',
      });
      curvesY.push({
        id: 'laplace',
        points: bayesMarginals.laplaceY,
        color: METHOD_COLORS.laplace,
        width: 1.65,
        dashArray: '5 3',
      });
    }
    return {
      curvesX,
      curvesY,
      title: 'Marginals',
      subtitle: 'peak = 1',
    };
  }, [visible, freqMarginals, bayesMarginals]);

  const handleDragPriorMean = useCallback((nextPt: readonly [number, number]) => {
    setPriorMu0(Number(nextPt[0].toFixed(2)));
    setPriorMu1(Number(nextPt[1].toFixed(2)));
  }, []);

  const draggablePriorMarker = useMemo<DraggableMarkerConfig | undefined>(
    () =>
      visible.laplace || visible.mcmc
        ? {
            pt: [clampedMu0, clampedMu1],
            color: '#356ba3',
            shape: 'triangle',
            allowCanvasDrag: true,
            ariaLabel: 'Drag to move Gaussian prior mean μ₀',
            onChange: handleDragPriorMean,
          }
        : undefined,
    [visible.laplace, visible.mcmc, clampedMu0, clampedMu1, handleDragPriorMean],
  );

  // Stage 2 memo (fast): query-point t* exact PPL & point-wise intervals for all 5 methods
  const query = useMemo(() => {
    const ppl = computePredictionProfile(
      model,
      clampedTStar,
      core.thetaHat,
      core.obsT,
      core.obsY,
      core.sigma,
      bounds,
      confidence,
      37,
    );

    const deltaPt = computeDeltaMethodBand(
      model,
      core.thetaHat,
      core.fim.covariance,
      [clampedTStar],
      core.sigmaNom,
      confidence,
    );
    const laplacePt = computeDeltaMethodBand(
      model,
      core.laplace.thetaMap,
      core.laplace.posteriorCov,
      [clampedTStar],
      core.sigmaNom,
      confidence,
    );
    const bootPt = intervalAtPoint(
      core.boot.samples.map((th) => model.predictAt(th, clampedTStar)),
      confidence,
    );
    const mcmcPt = intervalAtPoint(
      core.mcmcSamples.map((th) => model.predictAt(th, clampedTStar)),
      confidence,
    );

    const fimPred: readonly [number, number] = [deltaPt.confLower[0]!, deltaPt.confUpper[0]!];
    const laplacePred: readonly [number, number] = [
      laplacePt.confLower[0]!,
      laplacePt.confUpper[0]!,
    ];
    const pplPred: readonly [number | null, number | null] = [ppl.ciLower, ppl.ciUpper];

    // Discrepancy ratio across all finite intervals at t*
    const widths: number[] = [];
    const pushWidth = (lo: number | null, hi: number | null) => {
      if (lo !== null && hi !== null && Number.isFinite(lo) && Number.isFinite(hi)) {
        const w = hi - lo;
        if (w > 1e-8) widths.push(w);
      }
    };
    pushWidth(fimPred[0], fimPred[1]);
    pushWidth(laplacePred[0], laplacePred[1]);
    pushWidth(pplPred[0], pplPred[1]);
    pushWidth(bootPt[0], bootPt[1]);
    pushWidth(mcmcPt[0], mcmcPt[1]);

    const maxWidthRatio =
      widths.length >= 2 ? Math.max(...widths) / Math.max(Math.min(...widths), 1e-9) : 1.0;

    // Profile vs. Delta width ratio at t*
    const deltaW = fimPred[1] - fimPred[0];
    const pplW =
      ppl.ciLower !== null && ppl.ciUpper !== null ? ppl.ciUpper - ppl.ciLower : null;
    const pplVsDelta =
      pplW !== null && Number.isFinite(deltaW) && deltaW > 1e-8 ? pplW / deltaW : null;

    return {
      ppl,
      fimPred,
      laplacePred,
      pplPred,
      bootPred: bootPt,
      mcmcPred: mcmcPt,
      maxWidthRatio,
      pplVsDelta,
    };
  }, [model, clampedTStar, core, bounds, confidence]);

  // Parameter-space layers controlled by the 5 method overlay toggles
  const paramPolylines: PolylineLayer[] = [];
  if (visible.laplace || visible.mcmc) {
    paramPolylines.push({
      points: core.priorCircle,
      color: '#356ba3',
      width: 1.45,
      dashArray: '2 3',
      opacity: 0.8,
    });
  }
  if (visible.profile) {
    for (const loop of core.exactProfileLoops) {
      paramPolylines.push({
        points: loop,
        color: METHOD_COLORS.profile,
        width: 2.3,
        opacity: 0.95,
      });
    }
  }
  if (visible.fim && core.fimEllipse.length > 0) {
    paramPolylines.push({
      points: core.fimEllipse,
      color: METHOD_COLORS.fim,
      width: 2.1,
      opacity: 0.95,
    });
  }
  if (visible.laplace && core.laplaceEllipse.length > 0) {
    paramPolylines.push({
      points: core.laplaceEllipse,
      color: METHOD_COLORS.laplace,
      width: 2.1,
      dashArray: '6 4',
      opacity: 0.95,
    });
  }

  const paramScatters: ScatterLayer[] = [];
  if (visible.mcmc && core.mcmcCloud.length > 0) {
    paramScatters.push({
      points: core.mcmcCloud,
      color: METHOD_COLORS.mcmc,
      radius: 2.4,
      opacity: 0.44,
    });
  }
  if (visible.bootstrap && core.bootCloud.length > 0) {
    paramScatters.push({
      points: core.bootCloud,
      color: METHOD_COLORS.bootstrap,
      radius: 2.5,
      opacity: 0.56,
    });
  }

  const paramSecondaryMarkers = visible.laplace
    ? [
        {
          pt: core.laplace.thetaMap,
          color: METHOD_COLORS.laplace,
          shape: 'circle' as const,
          opacity: 0.92,
        },
      ]
    : [];

  // Input-output prediction bands & curves
  const ioBands: BandLayer[] = [];
  const ioCurves: CurveLayer[] = [];
  if (visible.fim) {
    ioBands.push({
      t: core.deltaBand.tEval,
      lower: core.deltaBand.confLower,
      upper: core.deltaBand.confUpper,
      color: METHOD_COLORS.fim,
      opacity: 0.17,
    });
    ioCurves.push(
      { t: core.deltaBand.tEval, y: core.deltaBand.confLower, color: METHOD_COLORS.fim, width: 1.5, opacity: 0.9 },
      { t: core.deltaBand.tEval, y: core.deltaBand.confUpper, color: METHOD_COLORS.fim, width: 1.5, opacity: 0.9 },
    );
  }
  if (visible.laplace) {
    ioBands.push({
      t: core.laplaceBand.tEval,
      lower: core.laplaceBand.confLower,
      upper: core.laplaceBand.confUpper,
      color: METHOD_COLORS.laplace,
      opacity: 0.14,
    });
    ioCurves.push(
      { t: core.laplaceBand.tEval, y: core.laplaceBand.confLower, color: METHOD_COLORS.laplace, width: 1.5, dashed: true, opacity: 0.9 },
      { t: core.laplaceBand.tEval, y: core.laplaceBand.confUpper, color: METHOD_COLORS.laplace, width: 1.5, dashed: true, opacity: 0.9 },
    );
  }
  if (visible.bootstrap) {
    ioBands.push({
      t: core.boot.tEval,
      lower: core.boot.predCiLower,
      upper: core.boot.predCiUpper,
      color: METHOD_COLORS.bootstrap,
      opacity: 0.15,
    });
    ioCurves.push(
      { t: core.boot.tEval, y: core.boot.predCiLower, color: METHOD_COLORS.bootstrap, width: 1.4, opacity: 0.85 },
      { t: core.boot.tEval, y: core.boot.predCiUpper, color: METHOD_COLORS.bootstrap, width: 1.4, opacity: 0.85 },
    );
  }
  if (visible.mcmc) {
    ioBands.push({
      t: core.mcmcBand.tEval,
      lower: core.mcmcBand.lower,
      upper: core.mcmcBand.upper,
      color: METHOD_COLORS.mcmc,
      opacity: 0.16,
    });
    ioCurves.push(
      { t: core.mcmcBand.tEval, y: core.mcmcBand.lower, color: METHOD_COLORS.mcmc, width: 1.5, dashed: true, opacity: 0.9 },
      { t: core.mcmcBand.tEval, y: core.mcmcBand.upper, color: METHOD_COLORS.mcmc, width: 1.5, dashed: true, opacity: 0.9 },
    );
  }

  // Reference curves: true noiseless curve + MLE curve
  ioCurves.push(
    {
      t: core.ds.tGrid,
      y: core.ds.yTrueGrid,
      color: '#172b4d',
      width: 1.7,
      dashed: true,
      opacity: 0.82,
    },
    {
      t: core.tEval,
      y: core.mleCurve,
      color: '#0f172a',
      width: 1.6,
      opacity: 0.72,
    },
  );

  // Exact PPL capped vertical bracket at query point t*
  const ioIntervalMarkers: IntervalMarker[] = [];
  if (visible.profile && query.ppl.ciLower !== null && query.ppl.ciUpper !== null) {
    ioIntervalMarkers.push({
      x: clampedTStar,
      lower: query.ppl.ciLower,
      upper: query.ppl.ciUpper,
      color: METHOD_COLORS.profile,
      width: 3.4,
    });
  }

  const activeStep = STEP_META[step];

  // Contextual one-click demo preset tailored to the active synthesis step (never steals manual controls)
  const stepPreset = useMemo((): { readonly label: string; readonly apply: () => void } | null => {
    if (step === 1 && (baseModel.id !== 'linear' || sigmaScale > 1.2 || priorStd < 1.8)) {
      return {
        label: 'Try Linear Limit',
        apply: () => {
          onSelectModel('linear');
          onSetSigmaScale(1.0);
          setPriorStd(2.8);
          setMcmcMode('hmc');
        },
      };
    }
    if (step === 2 && (baseModel.id !== 'rational' || sigmaScale < 1.5)) {
      return {
        label: 'Try Curved Rational',
        apply: () => {
          onSelectModel('rational');
          onSetSigmaScale(1.8);
          setPriorStd(2.5);
          setMcmcMode('hmc');
          setTStarFrac(0.84);
        },
      };
    }
    if (step === 3 && priorStd > 0.65) {
      return {
        label: 'Try Tight Prior',
        apply: () => {
          if (baseModel.id === 'two-exponential') onSelectModel('rational');
          setPriorStd(0.45);
          setMcmcMode('hmc');
        },
      };
    }
    if (step === 4 && (baseModel.id !== 'two-exponential' || mcmcMode !== 'pt')) {
      return {
        label: baseModel.id !== 'two-exponential' ? 'Load Two-Exp. + PT' : 'Enable PT',
        apply: () => {
          if (baseModel.id !== 'two-exponential') onSelectModel('two-exponential');
          setPriorStd(2.5);
          setMcmcMode('pt');
        },
      };
    }
    return null;
  }, [step, baseModel.id, sigmaScale, priorStd, mcmcMode, onSelectModel, onSetSigmaScale]);

  const scorecardRows: readonly {
    readonly id: MethodId;
    readonly name: string;
    readonly ci0: string;
    readonly ci1: string;
    readonly predCi: string;
    readonly assumption: string;
    readonly warn?: boolean;
  }[] = [
    {
      id: 'fim',
      name: '1A/B · FIM / Delta',
      ci0: fmtInterval(core.fimCi0[0], core.fimCi0[1]),
      ci1: fmtInterval(core.fimCi1[0], core.fimCi1[1]),
      predCi: fmtInterval(query.fimPred[0], query.fimPred[1]),
      assumption: 'Local quad. · O(1)',
    },
    {
      id: 'laplace',
      name: '1C · Laplace',
      ci0: fmtInterval(core.laplaceCi0[0], core.laplaceCi0[1]),
      ci1: fmtInterval(core.laplaceCi1[0], core.laplaceCi1[1]),
      predCi: fmtInterval(query.laplacePred[0], query.laplacePred[1]),
      assumption: 'Local + prior · O(1)',
    },
    {
      id: 'profile',
      name: '2A/B · Profile',
      ci0: fmtInterval(core.prof0.ciLower, core.prof0.ciUpper),
      ci1: fmtInterval(core.prof1.ciLower, core.prof1.ciUpper),
      predCi: fmtInterval(query.pplPred[0], query.pplPred[1]),
      assumption: 'Exact valley · O(K opt)',
      warn:
        core.prof0.identifiability !== 'identifiable' ||
        core.prof1.identifiability !== 'identifiable',
    },
    {
      id: 'bootstrap',
      name: '3A · Bootstrap',
      ci0: fmtInterval(core.boot.paramCiLower[0], core.boot.paramCiUpper[0]),
      ci1: fmtInterval(core.boot.paramCiLower[1], core.boot.paramCiUpper[1]),
      predCi: fmtInterval(query.bootPred[0], query.bootPred[1]),
      assumption: 'Refit ensemble · O(B)',
    },
    {
      id: 'mcmc',
      name: mcmcMode === 'pt' ? '4D · MCMC (PT)' : '4C · MCMC (HMC)',
      ci0: fmtInterval(core.mcmcCi0[0], core.mcmcCi0[1]),
      ci1: fmtInterval(core.mcmcCi1[0], core.mcmcCi1[1]),
      predCi: fmtInterval(query.mcmcPred[0], query.mcmcPred[1]),
      assumption: mcmcMode === 'pt' ? 'Multi-mode + prior' : 'Exact post. + prior',
      warn:
        Boolean(model.exchangeSymmetric) &&
        Number.isFinite(core.mcmcModeUpper) &&
        Math.abs(core.mcmcModeUpper - 0.5) > 0.3,
    },
  ];

  const agreementTone =
    query.maxWidthRatio < 1.18
      ? 'is-ok'
      : query.maxWidthRatio < 1.45
        ? 'is-warn'
        : 'is-bad';

  const agreementLabel =
    query.maxWidthRatio < 1.18
      ? 'Close Agreement'
      : query.maxWidthRatio < 1.45
        ? 'Moderate Divergence'
        : 'Strong Divergence';

  const confPct = Math.round(confidence * 100);
  const modeSplitLabel =
    model.exchangeSymmetric && Number.isFinite(core.mcmcModeUpper)
      ? `${Math.round(core.mcmcModeUpper * 100)}% / ${Math.round((1 - core.mcmcModeUpper) * 100)}%`
      : Number.isFinite(core.fim.conditionNumber)
        ? core.fim.conditionNumber > 999
          ? core.fim.conditionNumber.toExponential(1)
          : core.fim.conditionNumber.toFixed(1)
        : '∞';

  return (
    <section className="subpage-frame">
      <div className="interactive-shell">
        <div className="interactive-main">
          {/* Top Row: Guided Synthesis + Method Toggles (left) & Head-to-Head Scorecard (right) */}
          <div className="m1-top-row is-m2">
            <div className="m1-narrative-card">
              <h2>5 · Head-to-Head Parametric UQ Comparison</h2>

              <div className="m1-controls-bar is-stacked">
                <div className="chip-group" role="group" aria-label="Synthesis takeaways">
                  {(
                    [
                      [1, '1. Linear Limit'],
                      [2, '2. Curvature'],
                      [3, '3. Priors'],
                      [4, '4. Multimodality'],
                    ] as readonly (readonly [CompareStep, string])[]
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
                    onClick={() => setStep((prev) => (prev === 4 ? 1 : ((prev + 1) as CompareStep)))}
                    title="Advance takeaway"
                  >
                    Step →
                  </button>
                  {stepPreset ? (
                    <button
                      type="button"
                      className="chip-btn"
                      onClick={stepPreset.apply}
                      title="Apply a model & noise configuration that highlights this takeaway"
                    >
                      {stepPreset.label}
                    </button>
                  ) : null}
                </div>

                <div className="chip-group" role="group" aria-label="Toggle method overlays">
                  {(['fim', 'laplace', 'profile', 'bootstrap', 'mcmc'] as const).map((id) => (
                    <button
                      key={id}
                      type="button"
                      className={visible[id] ? 'chip-btn is-accent' : 'chip-btn'}
                      onClick={() => toggleMethod(id)}
                      aria-pressed={visible[id]}
                      title={`Toggle ${METHOD_LABELS[id]} overlay`}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '0.3rem',
                      }}
                    >
                      <span
                        className="swatch-dot"
                        style={{
                          background: METHOD_COLORS[id],
                          opacity: visible[id] ? 1 : 0.35,
                        }}
                      />
                      {METHOD_LABELS[id]}
                    </button>
                  ))}
                </div>
              </div>

              <div className="m1-step-body">
                <div className="m1-eq-box">
                  <MathFormula tex={activeStep.tex} />
                </div>
                <p className="ws-subtitle">{activeStep.copy}</p>
              </div>

              <div className="metrics-strip">
                <div className="metric-box is-accent">
                  <span className="metric-label">
                    Width Spread @ <MathFormula tex="t^*" />
                  </span>
                  <span className="metric-value">{query.maxWidthRatio.toFixed(2)}×</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">PPL / Delta</span>
                  <span className="metric-value">
                    {query.pplVsDelta !== null ? `${query.pplVsDelta.toFixed(2)}×` : 'Unb.'}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    Prior Shift <MathFormula tex="\|\Delta\hat{\boldsymbol{\theta}}\|" />
                  </span>
                  <span className="metric-value">{core.priorShift.toFixed(2)}</span>
                </div>
                <div className="metric-box">
                  <span className="metric-label">
                    {model.exchangeSymmetric ? (
                      'MCMC Modes'
                    ) : (
                      <>
                        FIM <MathFormula tex="\kappa(\mathcal{I})" />
                      </>
                    )}
                  </span>
                  <span className="metric-value">{modeSplitLabel}</span>
                </div>
              </div>
            </div>

            {/* Top-Right Card: Side-by-Side 5-Method Scorecard */}
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  Head-to-Head {confPct}% Interval Scorecard (<MathFormula tex={`t^*=${clampedTStar.toFixed(2)}`} />)
                </span>
                <span className={`status-pill ${agreementTone}`}>{agreementLabel}</span>
              </div>
              <p className="viz-card-desc">
                All five methods evaluated on identical data (<MathFormula tex={`M=${core.obsT.length}`} />
                , <MathFormula tex={`\\sigma_0=${priorStd.toFixed(2)}`} />). Click any row to toggle
                its overlay below.
              </p>
              <div style={{ flex: 1, display: 'flex', alignItems: 'center', overflowX: 'auto' }}>
                <table className="score-table" aria-label="Five-method parametric UQ comparison">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th>
                        <MathFormula tex={p0Tex} /> CI/CrI
                      </th>
                      <th>
                        <MathFormula tex={p1Tex} /> CI/CrI
                      </th>
                      <th>
                        <MathFormula tex="f(t^*)" />
                      </th>
                      <th>Assumptions · Cost</th>
                    </tr>
                  </thead>
                  <tbody>
                    {scorecardRows.map((row) => (
                      <tr
                        key={row.id}
                        onClick={() => toggleMethod(row.id)}
                        style={{
                          cursor: 'pointer',
                          opacity: visible[row.id] ? 1 : 0.42,
                          background: row.warn ? 'rgba(217, 119, 6, 0.08)' : undefined,
                        }}
                        title={`Click to ${visible[row.id] ? 'hide' : 'show'} ${row.name}`}
                      >
                        <td>
                          <span
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '0.34rem',
                              whiteSpace: 'nowrap',
                            }}
                          >
                            <span
                              className="swatch-dot"
                              style={{ background: METHOD_COLORS[row.id] }}
                            />
                            {row.name}
                          </span>
                        </td>
                        <td style={{ whiteSpace: 'nowrap' }}>{row.ci0}</td>
                        <td style={{ whiteSpace: 'nowrap' }}>{row.ci1}</td>
                        <td style={{ whiteSpace: 'nowrap' }}>{row.predCi}</td>
                        <td style={{ whiteSpace: 'nowrap', fontSize: '0.7rem', color: 'var(--muted)' }}>
                          {row.assumption}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </figure>
          </div>

          {/* Bottom Row: Parameter Space Overlay (left) & Prediction Space Overlay (right) */}
          <div className="ws-grid-2 m1-bottom-row is-tall">
            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  1. Loss Landscape <MathFormula tex="L(\boldsymbol{\theta})" /> &amp; 1-D Marginals
                </span>
              </div>
              <p className="viz-card-desc">
                Contours sit on loss <MathFormula tex="L(\boldsymbol{\theta})" /> (
                <MathFormula
                  tex={String.raw`\Delta L = ${wilksThreshold(confidence).toFixed(2)}`}
                />
                ); margins overlay peak-normalized 1-D curves (Profile is{' '}
                <MathFormula tex={String.raw`e^{-\Delta L_{\mathrm{PL}}}`} />, not a PDF).
              </p>
              <div className="viz-plot-host">
                <CostLandscapePlot
                  costGrid={core.costGrid}
                  contours={core.bgContours}
                  bounds={bounds}
                  xLabel={p0Sym}
                  yLabel={p1Sym}
                  optimum={core.thetaHat}
                  showFold={Boolean(model.exchangeSymmetric)}
                  polylines={paramPolylines}
                  scatterLayers={paramScatters}
                  secondaryMarkers={paramSecondaryMarkers}
                  marginalCurves={marginalCurves}
                  draggableMarker={draggablePriorMarker}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color={METHOD_COLORS.fim} />
                  FIM
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color={METHOD_COLORS.laplace} />
                  Laplace
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color={METHOD_COLORS.profile} />
                  Profile
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: METHOD_COLORS.bootstrap }} />
                  Boot.
                </span>
                <span className="viz-legend-item">
                  <span className="swatch-dot" style={{ background: METHOD_COLORS.mcmc }} />
                  {mcmcMode === 'pt' ? 'PT' : 'HMC'}
                </span>
                {visible.laplace || visible.mcmc ? (
                  <span className="viz-legend-item">
                    <span
                      className="swatch-triangle"
                      style={{ borderBottomColor: '#356ba3' }}
                    />
                    <LegendSwatch kind="dotted" color="#356ba3" />
                    Prior (<MathFormula tex="1\sigma" />)
                  </span>
                ) : null}
              </div>
            </figure>

            <figure className="viz-card">
              <div className="viz-card-head">
                <span className="viz-caption">
                  2. Input–Output Space: Epistemic {confPct}% Bands &amp; Exact PPL at{' '}
                  <MathFormula tex={`t^*=${clampedTStar.toFixed(2)}`} />
                </span>
              </div>
              <p className="viz-card-desc">
                Click anywhere to move <MathFormula tex="t^*" /> and compare Delta, Laplace,
                Bootstrap, and MCMC bands against the capped teal PPL interval.
              </p>
              <div className="viz-plot-host">
                <PredictionBandPlot
                  xDomain={baseModel.inputDomain}
                  height={374}
                  bands={ioBands}
                  curves={ioCurves}
                  intervalMarkers={ioIntervalMarkers}
                  verticalLine={{
                    x: clampedTStar,
                    color: METHOD_COLORS.profile,
                    label: `t*=${clampedTStar.toFixed(2)}`,
                  }}
                  points={[
                    {
                      t: core.obsT,
                      y: core.obsY,
                      color: '#c2410c',
                      radius: 2.8,
                      opacity: 0.85,
                    },
                  ]}
                  onClickCanvas={(tVal) => {
                    const frac = (tVal - domLo) / Math.max(domHi - domLo, 1e-9);
                    setTStarFrac(Math.max(0.02, Math.min(0.98, frac)));
                  }}
                />
              </div>
              <div className="viz-legend">
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color={METHOD_COLORS.fim} />
                  Delta
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color={METHOD_COLORS.laplace} />
                  Laplace
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color={METHOD_COLORS.profile} />
                  PPL @ <MathFormula tex="t^*" />
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="solid" color={METHOD_COLORS.bootstrap} />
                  Boot.
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color={METHOD_COLORS.mcmc} />
                  MCMC
                </span>
                <span className="viz-legend-item">
                  <LegendSwatch kind="dashed" color="#172b4d" />
                  True
                </span>
              </div>
            </figure>
          </div>
        </div>

        {/* Right Sidebar: Focused Shared Controls */}
        <aside className="interactive-sidebar">
          <ModelSelectorSidebar
            model={model}
            parameterization={paramMode}
            onSelectModel={onSelectModel}
            onSetParameterization={onSetParameterization}
            parameterBounds={bounds}
            onSetParameterBound={onSetParameterBound}
            onResetParameterBounds={onResetParameterBounds}
            sigmaScale={sigmaScale}
            onSetSigmaScale={onSetSigmaScale}
            onReset={() => {
              onResetAll();
              setStep(1);
              setSeed(29);
              setPriorStd(2.5);
              const [d0, d1] = defaultPriorMeanForModel('rational', 'raw', bounds);
              setPriorMu0(d0);
              setPriorMu1(d1);
              setMcmcMode('hmc');
              setTStarFrac(0.76);
              setVisible({
                fim: true,
                laplace: true,
                profile: true,
                bootstrap: true,
                mcmc: true,
              });
            }}
            selectId="m2-compare-model"
          />

          <div className="sidebar-card">
            <div className="sidebar-card-title">
              <span>Comparison Controls</span>
              <button
                type="button"
                className="chip-btn"
                style={{ textTransform: 'none', whiteSpace: 'nowrap' }}
                onClick={() => setSeed((s) => s + 17)}
                title="Draw a fresh noisy dataset and recompute all five methods"
              >
                Resample
              </button>
            </div>

            <div className="toggle-row">
              <span>Confidence</span>
              <div className="chip-group">
                {([0.68, 0.9, 0.95] as const).map((c) => (
                  <button
                    key={c}
                    type="button"
                    className={Math.abs(confidence - c) < 1e-3 ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => onSetConfidence(c)}
                  >
                    {Math.round(c * 100)}%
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
                min={0.04}
                max={0.96}
                step={0.02}
                value={tStarFrac}
                onChange={(e) => setTStarFrac(Number(e.target.value))}
              />
              <span className="slider-val">{clampedTStar.toFixed(2)}</span>
            </label>

            <div className="toggle-row">
              <span>Query Preset</span>
              <div className="chip-group">
                {(
                  [
                    ['Anchor', 0.16],
                    ['Interp.', 0.5],
                    ['Extrap.', 0.92],
                  ] as const
                ).map(([label, frac]) => (
                  <button
                    key={label}
                    type="button"
                    className={Math.abs(tStarFrac - frac) < 0.04 ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => setTStarFrac(frac)}
                  >
                    {label}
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
                setPriorMu0(Number(core.thetaHat[0].toFixed(2)));
                setPriorMu1(Number(core.thetaHat[1].toFixed(2)));
              }}
              minSigma={0.3}
              maxSigma={3.5}
            />

            <div className="sidebar-subdivider">
              <div className="toggle-row">
                <span>MCMC Engine</span>
                <div className="chip-group">
                  <button
                    type="button"
                    className={mcmcMode === 'hmc' ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => setMcmcMode('hmc')}
                    title="Gradient-guided Hamiltonian Monte Carlo (unimodal)"
                  >
                    HMC
                  </button>
                  <button
                    type="button"
                    className={mcmcMode === 'pt' ? 'chip-btn is-accent' : 'chip-btn'}
                    onClick={() => setMcmcMode('pt')}
                    title="4-rung Parallel Tempering (crosses multimodal barriers)"
                  >
                    Parallel Temp.
                  </button>
                </div>
              </div>
            </div>
          </div>
        </aside>
      </div>
    </section>
  );
}
