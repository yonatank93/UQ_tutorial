import { predict } from './core';
import { findBestFit } from './optimizer';
import { createRng } from './prng';
import type { Bounds, ModelDefinition, Vector } from './types';

export type BootstrapKind = 'parametric' | 'residual' | 'pairs';

export type BootstrapRegime =
  | 'well-specified'
  | 'misspecified'
  | 'heteroscedastic'
  | 'heavy-tailed'
  | 'correlated';

export interface BootstrapDataset {
  readonly regime: BootstrapRegime;
  readonly tTrain: readonly number[];
  readonly yTrain: readonly number[];
  readonly sigmaTrain: readonly number[];
  readonly tGrid: readonly number[];
  readonly yTrueGrid: readonly number[];
  readonly trueThetaRaw: readonly [number, number];
}

export interface BootstrapReplicate {
  readonly tBoot: readonly number[];
  readonly yBoot: readonly number[];
  /** For Pairs bootstrap: how many times each original observation index i was drawn (0, 1, 2, ...) */
  readonly drawCounts: readonly number[];
  /** For Residual & Pairs bootstrap: original observation index copied into slot m */
  readonly donorIndices: readonly number[];
  readonly theta: readonly [number, number];
  readonly curve: readonly number[];
}

export interface BootstrapResult {
  readonly kind: BootstrapKind;
  readonly thetaHat: [number, number];
  readonly samples: readonly (readonly [number, number])[];
  readonly paramMean: [number, number];
  readonly paramStd: [number, number];
  readonly paramCiLower: [number, number];
  readonly paramCiUpper: [number, number];
  readonly tEval: readonly number[];
  readonly predMean: readonly number[];
  readonly predStd: readonly number[];
  readonly predCiLower: readonly number[];
  readonly predCiUpper: readonly number[];
  readonly sampleCurves: readonly (readonly number[])[];
  /** Individual resampled datasets & refits for interactive replicate playback */
  readonly replicates: readonly BootstrapReplicate[];
}

export function quantileSorted(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return NaN;
  const pos = Math.max(0, Math.min(1, q)) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const frac = pos - lo;
  return sorted[lo]! * (1 - frac) + sorted[hi]! * frac;
}

/**
 * Generate a multi-point synthetic dataset on any canonical model (Linear, Rational, Two-Exponential)
 * using the underlying physical raw defaults so Raw <-> Log reparameterization keeps data identical.
 */
export function makeBootstrapDataset(
  baseModel: ModelDefinition,
  regime: BootstrapRegime = 'well-specified',
  nTrain = 24,
  sigmaScale = 1.0,
  seed = 17,
): BootstrapDataset {
  const rng = createRng(seed);
  const [domLo, domHi] = baseModel.inputDomain;
  const span = Math.max(domHi - domLo, 1e-6);
  const trueThetaRaw: readonly [number, number] = [
    baseModel.parameters[0]?.defaultValue ?? 1,
    baseModel.parameters[1]?.defaultValue ?? 1,
  ];

  // Calibrated nominal noise per canonical model so M=24 yields crisp, visible parameter & curve spread
  const baseNom =
    baseModel.id === 'linear'
      ? 0.38
      : baseModel.id === 'two-exponential'
        ? 0.16
        : 0.065;
  const nomSigma = Math.max(0.005, baseNom * sigmaScale);

  // Structural discrepancy amplitude scaled to each model's physical output scale
  const discAmp =
    regime === 'misspecified'
      ? baseModel.id === 'linear'
        ? 0.48
        : baseModel.id === 'two-exponential'
          ? 0.24
          : 0.115
      : 0;

  const evalTrue = (t: number): number => {
    const base = baseModel.predictAt(trueThetaRaw, t);
    if (discAmp === 0) return base;
    const u = (t - domLo) / span;
    return base + discAmp * Math.sin(2.6 * Math.PI * u + 0.35);
  };

  // Jittered stratified design points across [domLo + 0.03*span, domHi - 0.03*span]
  const tTrain: number[] = [];
  const loT = domLo + 0.03 * span;
  const hiT = domHi - 0.03 * span;
  for (let i = 0; i < nTrain; i += 1) {
    const frac = (i + 0.2 + 0.6 * rng.next()) / nTrain;
    tTrain.push(loT + frac * (hiT - loT));
  }
  tTrain.sort((a, b) => a - b);

  // Heteroscedastic fan profile normalized to preserve mean variance = nomSigma^2
  const fanRatio = 4.2;
  const rmsFactor = Math.sqrt((fanRatio * fanRatio - 1) / (2 * Math.log(fanRatio)));

  // Stationary AR(1) state for correlated (non-independent) noise regime
  const arRho = 0.85;
  const arInnovScale = Math.sqrt(1 - arRho * arRho);
  let arPrev = 0;

  const yTrain = tTrain.map((t, i) => {
    const u = Math.max(0, Math.min(1, (t - domLo) / span));
    const localSig =
      regime === 'heteroscedastic' ? (nomSigma * Math.pow(fanRatio, u)) / rmsFactor : nomSigma;
    let eps: number;
    if (regime === 'heavy-tailed') {
      eps = rng.next() < 0.14 ? rng.normal(0, localSig * 4.4) : rng.normal(0, localSig * 0.85);
    } else if (regime === 'correlated') {
      arPrev = i === 0 ? rng.normal(0, localSig) : arRho * arPrev + arInnovScale * rng.normal(0, localSig);
      eps = arPrev;
    } else {
      eps = rng.normal(0, localSig);
    }
    return evalTrue(t) + eps;
  });

  const sigmaTrain = tTrain.map(() => nomSigma);
  const nGrid = 96;
  const tGrid = Array.from({ length: nGrid }, (_, i) => domLo + (span * i) / (nGrid - 1));
  const yTrueGrid = tGrid.map(evalTrue);

  return {
    regime,
    tTrain,
    yTrain,
    sigmaTrain,
    tGrid,
    yTrueGrid,
    trueThetaRaw,
  };
}

export function runBootstrap(
  model: ModelDefinition,
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  bounds: readonly [Bounds, Bounds],
  kind: BootstrapKind,
  nBoot: number,
  tEval: Vector,
  seed = 1717,
  alpha = 0.05,
): BootstrapResult {
  const mle = findBestFit(model, observationPoints, data, sigma, bounds);
  const thetaHat = mle.theta;
  const yHat = predict(model, thetaHat, observationPoints);
  const m = observationPoints.length;

  const rawRes = data.map((yi, i) => yi - yHat[i]!);
  const meanRes = rawRes.reduce((acc, v) => acc + v, 0) / Math.max(m, 1);
  const dofScale = Math.sqrt(m / Math.max(m - 2, 1));
  const adjRes = rawRes.map((r) => (r - meanRes) * dofScale);

  const rng = createRng(seed);
  const samples: [number, number][] = [];
  const replicates: BootstrapReplicate[] = [];

  for (let b = 0; b < nBoot; b += 1) {
    let tBoot: number[] = [...observationPoints];
    let yBoot: number[] = [];
    let sBoot: number[] = [...sigma];
    const drawCounts = new Array<number>(m).fill(kind === 'pairs' ? 0 : 1);
    const donorIndices: number[] = [];

    if (kind === 'parametric') {
      yBoot = yHat.map((yh, i) => yh + rng.normal(0, sigma[i]!));
    } else if (kind === 'residual') {
      yBoot = yHat.map((yh) => {
        const idx = rng.int(m);
        donorIndices.push(idx);
        return yh + adjRes[idx]!;
      });
    } else {
      tBoot = [];
      sBoot = [];
      for (let i = 0; i < m; i += 1) {
        const idx = rng.int(m);
        drawCounts[idx] = drawCounts[idx]! + 1;
        donorIndices.push(idx);
        tBoot.push(observationPoints[idx]!);
        yBoot.push(data[idx]!);
        sBoot.push(sigma[idx]!);
      }
    }

    const fitB = findBestFit(model, tBoot, yBoot, sBoot, bounds, thetaHat);
    if (Number.isFinite(fitB.theta[0]) && Number.isFinite(fitB.theta[1])) {
      const curve = predict(model, fitB.theta, tEval);
      samples.push(fitB.theta);
      replicates.push({
        tBoot,
        yBoot,
        drawCounts,
        donorIndices,
        theta: fitB.theta,
        curve,
      });
    }
  }

  const n = Math.max(1, samples.length);
  const s0 = samples.map((p) => p[0]);
  const s1 = samples.map((p) => p[1]);
  const m0 = s0.reduce((a, v) => a + v, 0) / n;
  const m1 = s1.reduce((a, v) => a + v, 0) / n;
  const sd0 = Math.sqrt(s0.reduce((a, v) => a + (v - m0) ** 2, 0) / Math.max(n - 1, 1));
  const sd1 = Math.sqrt(s1.reduce((a, v) => a + (v - m1) ** 2, 0) / Math.max(n - 1, 1));
  const s0Sorted = [...s0].sort((a, b) => a - b);
  const s1Sorted = [...s1].sort((a, b) => a - b);

  const curves = replicates.map((r) => r.curve);
  const predMean: number[] = [];
  const predStd: number[] = [];
  const predCiLower: number[] = [];
  const predCiUpper: number[] = [];

  for (let i = 0; i < tEval.length; i += 1) {
    const col = curves.map((c) => c[i]!);
    const mu = col.reduce((a, v) => a + v, 0) / n;
    const sd = Math.sqrt(col.reduce((a, v) => a + (v - mu) ** 2, 0) / Math.max(n - 1, 1));
    col.sort((a, b) => a - b);
    predMean.push(mu);
    predStd.push(sd);
    predCiLower.push(quantileSorted(col, 0.5 * alpha));
    predCiUpper.push(quantileSorted(col, 1 - 0.5 * alpha));
  }

  return {
    kind,
    thetaHat,
    samples,
    paramMean: [m0, m1],
    paramStd: [sd0, sd1],
    paramCiLower: [quantileSorted(s0Sorted, 0.5 * alpha), quantileSorted(s1Sorted, 0.5 * alpha)],
    paramCiUpper: [quantileSorted(s0Sorted, 1 - 0.5 * alpha), quantileSorted(s1Sorted, 1 - 0.5 * alpha)],
    tEval: [...tEval],
    predMean,
    predStd,
    predCiLower,
    predCiUpper,
    sampleCurves: curves.slice(0, 28),
    replicates,
  };
}
