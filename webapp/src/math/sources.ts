import { createRng } from './prng';
import { findBestFit } from './optimizer';
import { computeDeltaMethodBand, computeFimAnalysis } from './fim';
import { getDefaultParameterBounds, predict } from './core';
import type { Bounds, ModelDefinition } from './types';

export type DiscrepancyShape = 'oscillatory' | 'smooth-bump';
export type NoiseAssumptionMode = 'gaussian' | 'heteroscedastic' | 'heavy-tailed';

export interface ModelSliderConfig {
  readonly noiseMin: number;
  readonly noiseMax: number;
  readonly noiseStep: number;
  readonly noiseDecimals: number;
  readonly noiseDefault: number;
  readonly discMax: number;
  readonly discStep: number;
  readonly discDefault: number;
  readonly discDecimals: number;
}

export function getSourcesSliderConfig(modelId: string): ModelSliderConfig {
  if (modelId === 'linear') {
    return {
      noiseMin: 0.05,
      noiseMax: 1.0,
      noiseStep: 0.01,
      noiseDecimals: 2,
      noiseDefault: 0.35,
      discMax: 0.9,
      discStep: 0.02,
      discDefault: 0.45,
      discDecimals: 2,
    };
  }
  if (modelId === 'two-exponential') {
    return {
      noiseMin: 0.04,
      noiseMax: 0.5,
      noiseStep: 0.01,
      noiseDecimals: 2,
      noiseDefault: 0.16,
      discMax: 0.45,
      discStep: 0.01,
      discDecimals: 2,
      discDefault: 0.22,
    };
  }
  return {
    noiseMin: 0.015,
    noiseMax: 0.22,
    noiseStep: 0.005,
    noiseDecimals: 3,
    noiseDefault: 0.06,
    discMax: 0.22,
    discStep: 0.005,
    discDecimals: 3,
    discDefault: 0.11,
  };
}

/**
 * Evaluate true model baseline using the underlying raw canonical defaults so
 * switching Raw <-> Log parameterization never alters the physical data-generating process.
 */
function evalPhysicalBaseline(baseModel: ModelDefinition, tVals: readonly number[]): number[] {
  const thetaTrue = baseModel.parameters.map((p) => p.defaultValue);
  return predict(baseModel, thetaTrue, tVals);
}

/** Normalized structural discrepancy delta(t) orthogonal to low-order canonical models */
function evalDiscrepancy(
  tVals: readonly number[],
  domain: Bounds,
  amplitude: number,
  shape: DiscrepancyShape,
): number[] {
  if (Math.abs(amplitude) < 1e-12) return tVals.map(() => 0);
  const span = Math.max(domain[1] - domain[0], 1e-9);
  return tVals.map((t) => {
    const u = (t - domain[0]) / span;
    if (shape === 'smooth-bump') {
      const z = (u - 0.52) / 0.21;
      return amplitude * (Math.exp(-z * z) - 0.38);
    }
    return amplitude * Math.sin(2.5 * Math.PI * u + 0.35);
  });
}

/** Local noise standard deviation profile sigma(t) for heteroscedastic experiments */
function evalLocalSigma(
  tVals: readonly number[],
  domain: Bounds,
  baseSigma: number,
  mode: NoiseAssumptionMode,
  fanRatio: number,
): number[] {
  if (mode !== 'heteroscedastic') {
    return tVals.map(() => baseSigma);
  }
  const span = Math.max(domain[1] - domain[0], 1e-9);
  const ratio = Math.max(1.2, fanRatio);
  // Smooth exponential variance growth sigma(u) ~ ratio^u, normalized so mean(sigma^2) = baseSigma^2
  const rmsFactor = Math.sqrt((ratio * ratio - 1) / (2 * Math.log(ratio)));
  return tVals.map((t) => {
    const u = Math.max(0, Math.min(1, (t - domain[0]) / span));
    return (baseSigma * Math.pow(ratio, u)) / rmsFactor;
  });
}

export interface ScalingPoint {
  readonly m: number;
  readonly epistemicRms: number;
  readonly aleatoricSigma: number;
  readonly biasRms: number;
  readonly naiveTotalRms: number;
  readonly trueTotalRms: number;
}

export interface SimulatedTestPoint {
  readonly t: number;
  readonly y: number;
  readonly insidePred95: boolean;
}

export interface SourcesAnalysisResult {
  readonly tGrid: readonly number[];
  readonly trainEnd: number;
  readonly yTrueGrid: readonly number[];
  readonly yProjGrid: readonly number[];
  readonly deltaPerpGrid: readonly number[];
  readonly yFitGrid: readonly number[];
  readonly confLower: readonly number[];
  readonly confUpper: readonly number[];
  readonly predLower: readonly number[];
  readonly predUpper: readonly number[];
  readonly trueSigmaGrid: readonly number[];
  /** Ensemble of plausible curves f(t; theta^(k)) drawn from parameter uncertainty */
  readonly epistemicCurves: readonly (readonly number[])[];
  /** Fresh simulated future observations y_new across the full t-domain */
  readonly testNewPoints: readonly SimulatedTestPoint[];
  readonly tTrain: readonly number[];
  readonly yTrain: readonly number[];
  readonly residuals: readonly number[];
  readonly standardizedResiduals: readonly number[];
  readonly outlierFlags: readonly boolean[];
  readonly thetaHat: readonly [number, number];
  readonly assumedSigma: number;
  readonly empiricalRms: number;
  readonly epistemicRms: number;
  readonly biasRms: number;
  readonly trueCurveCoverage95: number;
  readonly predCoverage95: number;
  readonly leftCoverage95: number;
  readonly rightCoverage95: number;
  readonly outlierFraction: number;
  readonly maxAbsZ: number;
  readonly scalingCurve: readonly ScalingPoint[];
  readonly histogramBins: readonly {
    readonly center: number;
    readonly lo: number;
    readonly hi: number;
    readonly density: number;
    readonly isTail: boolean;
  }[];
}

export interface ComputeSourcesOptions {
  /** Base raw canonical model (provides physical ground-truth baseline & domain) */
  readonly baseModel: ModelDefinition;
  /** Active model (raw or log-reparameterized) used for fitting & FIM */
  readonly activeModel: ModelDefinition;
  /** Parameter bounds in activeModel coordinates */
  readonly bounds?: readonly [Bounds, Bounds];
  readonly nTrain: number;
  readonly noiseSigma: number;
  readonly discrepancyAmplitude?: number;
  readonly discrepancyShape?: DiscrepancyShape;
  readonly noiseMode?: NoiseAssumptionMode;
  /** Right-to-left sigma ratio in heteroscedastic mode (default 4.0) */
  readonly fanRatio?: number;
  /** Contaminating outlier probability in heavy-tailed mode (default 0.12) */
  readonly outlierRate?: number;
  /**
   * When true (Section 4), estimate constant sigma_hat from empirical residuals (naive OLS)
   * rather than plugging in the true nominal noiseSigma.
   */
  readonly estimateSigmaFromResiduals?: boolean;
  /**
   * Fraction of the input domain containing training observations (default 1.0).
   * Setting e.g. 0.75 leaves the rightmost 25% as a visible extrapolation region.
   */
  readonly trainDomainFraction?: number;
  readonly seed?: number;
}

const SCALING_M_VALUES = [8, 12, 16, 22, 30, 40, 56, 76, 100, 120] as const;

export function computeSourcesAnalysis({
  baseModel,
  activeModel,
  bounds: boundsOverride,
  nTrain,
  noiseSigma,
  discrepancyAmplitude = 0,
  discrepancyShape = 'oscillatory',
  noiseMode = 'gaussian',
  fanRatio = 4.0,
  outlierRate = 0.12,
  estimateSigmaFromResiduals = false,
  trainDomainFraction = 1.0,
  seed = 42,
}: ComputeSourcesOptions): SourcesAnalysisResult {
  const bounds = boundsOverride ?? getDefaultParameterBounds(activeModel);
  const domain = baseModel.inputDomain;
  const span = domain[1] - domain[0];
  const trainFrac = Math.max(0.35, Math.min(1.0, trainDomainFraction));
  const trainEnd = domain[0] + trainFrac * span;
  const trainSpan = trainEnd - domain[0];
  const nGrid = 84;
  const tGrid = Array.from({ length: nGrid }, (_, i) => domain[0] + (span * i) / (nGrid - 1));

  // True physical signal = baseline canonical model + structural discrepancy delta(t)
  const yBaseGrid = evalPhysicalBaseline(baseModel, tGrid);
  const deltaGrid = evalDiscrepancy(tGrid, domain, discrepancyAmplitude, discrepancyShape);
  const yTrueGrid = yBaseGrid.map((v, i) => v + deltaGrid[i]!);
  const trueSigmaGrid = evalLocalSigma(tGrid, domain, noiseSigma, noiseMode, fanRatio);

  // Infinite-data (M -> inf) noiseless projection onto activeModel manifold M
  const projOpt =
    Math.abs(discrepancyAmplitude) > 1e-12
      ? findBestFit(
          activeModel,
          tGrid,
          yTrueGrid,
          tGrid.map(() => 1),
          bounds,
        )
      : null;
  const yProjGrid = projOpt ? predict(activeModel, projOpt.theta, tGrid) : yTrueGrid;
  const deltaPerpGrid = yTrueGrid.map((v, i) => v - yProjGrid[i]!);
  const biasRms = Math.sqrt(
    deltaPerpGrid.reduce((acc, d) => acc + d * d, 0) / Math.max(deltaPerpGrid.length, 1),
  );

  // Stratified training inputs over [domain[0], trainEnd] so increasing M fills smoothly
  const rng = createRng(seed);
  const tTrain: number[] = [];
  for (let i = 0; i < nTrain; i += 1) {
    const jitter = (rng.next() - 0.5) * 0.65;
    const u = Math.max(0.02, Math.min(0.98, (i + 0.5 + jitter) / nTrain));
    tTrain.push(domain[0] + u * trainSpan);
  }
  tTrain.sort((a, b) => a - b);

  const yBaseTrain = evalPhysicalBaseline(baseModel, tTrain);
  const deltaTrain = evalDiscrepancy(tTrain, domain, discrepancyAmplitude, discrepancyShape);
  const yTrueTrain = yBaseTrain.map((v, i) => v + deltaTrain[i]!);
  const localSigmaTrain = evalLocalSigma(tTrain, domain, noiseSigma, noiseMode, fanRatio);

  const yTrain: number[] = [];
  const trueOutlierFlags: boolean[] = [];
  for (let i = 0; i < nTrain; i += 1) {
    let eps = rng.normal(0, localSigmaTrain[i]!);
    let isOut = false;
    if (noiseMode === 'heavy-tailed' && rng.next() < outlierRate) {
      eps = rng.normal(0, noiseSigma * 4.5);
      isOut = true;
    }
    yTrain.push(yTrueTrain[i]! + eps);
    trueOutlierFlags.push(isOut);
  }

  // Ordinary least squares fit under standard constant-sigma Gaussian assumption
  const unitSigma = tTrain.map(() => Math.max(noiseSigma, 1e-6));
  const fit = findBestFit(activeModel, tTrain, yTrain, unitSigma, bounds);
  const yHatTrain = predict(activeModel, fit.theta, tTrain);
  const residuals = yTrain.map((y, i) => y - yHatTrain[i]!);
  const sse = residuals.reduce((acc, r) => acc + r * r, 0);
  const empiricalRms = Math.sqrt(sse / Math.max(nTrain, 1));
  const olsSigmaHat = Math.sqrt(sse / Math.max(nTrain - 2, 1));
  const assumedSigma = estimateSigmaFromResiduals ? Math.max(olsSigmaHat, 1e-5) : noiseSigma;

  // FIM & Delta Method uncertainty bands under the assumed constant-sigma model
  const assumedSigmaVec = tTrain.map(() => assumedSigma);
  const fim = computeFimAnalysis(activeModel, fit.theta, tTrain, assumedSigmaVec);
  const band = computeDeltaMethodBand(activeModel, fit.theta, fim.covariance, tGrid, assumedSigma, 0.95);

  const epistemicRms = Math.sqrt(
    band.epistemicStd.reduce((acc, s) => acc + s * s, 0) / Math.max(band.epistemicStd.length, 1),
  );

  // Draw 24 plausible curves f(t; theta^(k)) from N(theta_hat, Sigma_hat) to visualize epistemic uncertainty
  const curveRng = createRng(seed + 4127);
  const cov = fim.covariance;
  const l00 = Math.sqrt(Math.max(cov[0][0], 0));
  const l10 = l00 > 1e-12 ? cov[1][0] / l00 : 0;
  const l11 = Math.sqrt(Math.max(cov[1][1] - l10 * l10, 0));
  const safe0Lo = activeModel.parameters[0]?.safeMin ?? -10;
  const safe0Hi = activeModel.parameters[0]?.safeMax ?? 20;
  const safe1Lo = activeModel.parameters[1]?.safeMin ?? -10;
  const safe1Hi = activeModel.parameters[1]?.safeMax ?? 20;
  const epistemicCurves: number[][] = [];
  for (let k = 0; k < 24; k += 1) {
    const z0 = curveRng.normal(0, 1);
    const z1 = curveRng.normal(0, 1);
    const th0 = Math.min(safe0Hi, Math.max(safe0Lo, fit.theta[0] + l00 * z0));
    const th1 = Math.min(safe1Hi, Math.max(safe1Lo, fit.theta[1] + l10 * z0 + l11 * z1));
    epistemicCurves.push(predict(activeModel, [th0, th1], tGrid));
  }

  // 95% coverage of the true underlying curve f_true(t) by the epistemic confidence band
  let trueHits = 0;
  for (let i = 0; i < nGrid; i += 1) {
    const yt = yTrueGrid[i]!;
    if (yt >= band.confLower[i]! && yt <= band.confUpper[i]!) trueHits += 1;
  }
  const trueCurveCoverage95 = trueHits / nGrid;

  // Empirical 95% predictive coverage on a fresh held-out test sample (N_test = 240)
  const testRng = createRng(seed + 7919);
  const nTest = 240;
  const tTest = Array.from({ length: nTest }, (_, i) => domain[0] + (span * (i + 0.5)) / nTest);
  const yBaseTest = evalPhysicalBaseline(baseModel, tTest);
  const deltaTest = evalDiscrepancy(tTest, domain, discrepancyAmplitude, discrepancyShape);
  const localSigmaTest = evalLocalSigma(tTest, domain, noiseSigma, noiseMode, fanRatio);
  const testBand = computeDeltaMethodBand(activeModel, fit.theta, fim.covariance, tTest, assumedSigma, 0.95);

  let predHits = 0;
  let leftHits = 0;
  let leftCount = 0;
  let rightHits = 0;
  let rightCount = 0;
  const lowCut = domain[0] + span / 3;
  const highCut = domain[0] + (2 * span) / 3;
  const testNewPoints: SimulatedTestPoint[] = [];
  const showStride = Math.max(1, Math.floor(nTest / 48));
  for (let i = 0; i < nTest; i += 1) {
    let eps = testRng.normal(0, localSigmaTest[i]!);
    if (noiseMode === 'heavy-tailed' && testRng.next() < outlierRate) {
      eps = testRng.normal(0, noiseSigma * 4.5);
    }
    const yNew = yBaseTest[i]! + deltaTest[i]! + eps;
    const hit = yNew >= testBand.predLower[i]! && yNew <= testBand.predUpper[i]!;
    if (hit) predHits += 1;
    if (i % showStride === 0) {
      testNewPoints.push({ t: tTest[i]!, y: yNew, insidePred95: hit });
    }
    if (tTest[i]! <= lowCut) {
      leftCount += 1;
      if (hit) leftHits += 1;
    } else if (tTest[i]! >= highCut) {
      rightCount += 1;
      if (hit) rightHits += 1;
    }
  }
  const predCoverage95 = predHits / nTest;
  const leftCoverage95 = leftHits / Math.max(leftCount, 1);
  const rightCoverage95 = rightHits / Math.max(rightCount, 1);

  // Standardized residuals & histogram for Section 4 diagnostics
  const standardizedResiduals = residuals.map((r) => r / Math.max(assumedSigma, 1e-6));
  const outlierFlags = standardizedResiduals.map((z, i) => Math.abs(z) > 1.96 || Boolean(trueOutlierFlags[i] && Math.abs(z) > 1.7));
  const exceedCount = standardizedResiduals.filter((z) => Math.abs(z) > 1.96).length;
  const outlierFraction = exceedCount / Math.max(nTrain, 1);
  const maxAbsZ = standardizedResiduals.reduce((acc, z) => Math.max(acc, Math.abs(z)), 0);

  // Standardized residual histogram over [-4.2, 4.2] (clamping extreme tails into edge bins)
  const histMin = -4.2;
  const histMax = 4.2;
  const nBins = 14;
  const binW = (histMax - histMin) / nBins;
  const counts = new Array<number>(nBins).fill(0);
  for (const z of standardizedResiduals) {
    const idx = Math.max(0, Math.min(nBins - 1, Math.floor((z - histMin) / binW)));
    counts[idx] = (counts[idx] ?? 0) + 1;
  }
  const histogramBins = counts.map((cnt, i) => {
    const lo = histMin + i * binW;
    const hi = lo + binW;
    const center = 0.5 * (lo + hi);
    return {
      center,
      lo,
      hi,
      density: cnt / Math.max(nTrain * binW, 1e-9),
      isTail: Math.abs(center) > 1.96,
    };
  });

  // Analytical M-scaling curve computed at infinite-data projection theta_bar on matching training span
  const refTheta = projOpt ? projOpt.theta : fit.theta;
  const refN = 40;
  const refT = Array.from({ length: refN }, (_, i) => domain[0] + (trainSpan * (i + 0.5)) / refN);
  const refFim = computeFimAnalysis(
    activeModel,
    refTheta,
    refT,
    refT.map(() => noiseSigma),
  );
  const refBand = computeDeltaMethodBand(activeModel, refTheta, refFim.covariance, tGrid, noiseSigma, 0.95);
  const refEpiRms = Math.sqrt(
    refBand.epistemicStd.reduce((acc, s) => acc + s * s, 0) / Math.max(refBand.epistemicStd.length, 1),
  );

  const scalingCurve: ScalingPoint[] = SCALING_M_VALUES.map((m) => {
    const epi = refEpiRms * Math.sqrt(refN / m);
    const naiveTot = Math.hypot(epi, noiseSigma);
    const trueTot = Math.sqrt(biasRms * biasRms + epi * epi + noiseSigma * noiseSigma);
    return {
      m,
      epistemicRms: epi,
      aleatoricSigma: noiseSigma,
      biasRms,
      naiveTotalRms: naiveTot,
      trueTotalRms: trueTot,
    };
  });

  return {
    tGrid,
    trainEnd,
    yTrueGrid,
    yProjGrid,
    deltaPerpGrid,
    yFitGrid: band.mean,
    confLower: band.confLower,
    confUpper: band.confUpper,
    predLower: band.predLower,
    predUpper: band.predUpper,
    trueSigmaGrid,
    epistemicCurves,
    testNewPoints,
    tTrain,
    yTrain,
    residuals,
    standardizedResiduals,
    outlierFlags,
    thetaHat: fit.theta,
    assumedSigma,
    empiricalRms,
    epistemicRms,
    biasRms,
    trueCurveCoverage95,
    predCoverage95,
    leftCoverage95,
    rightCoverage95,
    outlierFraction,
    maxAbsZ,
    scalingCurve,
    histogramBins,
  };
}
