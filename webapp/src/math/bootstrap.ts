import { predict } from './core';
import { findBestFit } from './optimizer';
import { createRng } from './prng';
import type { Bounds, ModelDefinition, Vector } from './types';

export type BootstrapKind = 'parametric' | 'residual' | 'pairs';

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
}

export function quantileSorted(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return NaN;
  const pos = Math.max(0, Math.min(1, q)) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const frac = pos - lo;
  return sorted[lo]! * (1 - frac) + sorted[hi]! * frac;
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

  for (let b = 0; b < nBoot; b += 1) {
    let tBoot: number[] = [...observationPoints];
    let yBoot: number[] = [];
    let sBoot: number[] = [...sigma];

    if (kind === 'parametric') {
      yBoot = yHat.map((yh, i) => yh + rng.normal(0, sigma[i]!));
    } else if (kind === 'residual') {
      yBoot = yHat.map((yh) => yh + adjRes[rng.int(m)]!);
    } else {
      tBoot = [];
      sBoot = [];
      for (let i = 0; i < m; i += 1) {
        const idx = rng.int(m);
        tBoot.push(observationPoints[idx]!);
        yBoot.push(data[idx]!);
        sBoot.push(sigma[idx]!);
      }
    }

    const fitB = findBestFit(model, tBoot, yBoot, sBoot, bounds, thetaHat);
    if (Number.isFinite(fitB.theta[0]) && Number.isFinite(fitB.theta[1])) {
      samples.push(fitB.theta);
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

  const curves = samples.map((th) => predict(model, th, tEval));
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
  };
}
