import { normalCdf, normalPdf, normalQuantile } from './core';
import type { Vector } from './types';

export interface CalibrationScorecard {
  readonly nominalCoverage: number;
  readonly empiricalCoverage: number;
  readonly meanIntervalWidth: number;
  readonly miscalibrationArea: number;
  readonly nll: number;
  readonly crps: number;
  readonly rmse: number;
  readonly nominalLevels: readonly number[];
  readonly observedLevels: readonly number[];
}

export function computeEmpiricalCoverage(yTrue: Vector, lower: Vector, upper: Vector): number {
  let hits = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    const y = yTrue[i]!;
    if (y >= lower[i]! && y <= upper[i]!) hits += 1;
  }
  return hits / Math.max(yTrue.length, 1);
}

export function computeMeanIntervalWidth(lower: Vector, upper: Vector): number {
  let sum = 0;
  for (let i = 0; i < lower.length; i += 1) sum += upper[i]! - lower[i]!;
  return sum / Math.max(lower.length, 1);
}

export function computeCalibrationCurve(
  yTrue: Vector,
  mean: Vector,
  std: Vector,
  nLevels = 19,
): { nominalLevels: number[]; observedLevels: number[] } {
  const nominalLevels = Array.from({ length: nLevels }, (_, i) => 0.05 + (0.94 * i) / (nLevels - 1));
  const absZ = yTrue.map((y, i) => Math.abs(y - mean[i]!) / Math.max(std[i]!, 1e-10));
  const observedLevels = nominalLevels.map((p) => {
    const zThresh = normalQuantile(0.5 + 0.5 * p);
    let hits = 0;
    for (const z of absZ) {
      if (z <= zThresh) hits += 1;
    }
    return hits / Math.max(absZ.length, 1);
  });
  return { nominalLevels, observedLevels };
}

export function computeMiscalibrationArea(nominal: Vector, observed: Vector): number {
  const x = [0, ...nominal, 1];
  const y = [0, ...observed, 1];
  let area = 0;
  for (let i = 0; i < x.length - 1; i += 1) {
    const dx = x[i + 1]! - x[i]!;
    const e0 = Math.abs(y[i]! - x[i]!);
    const e1 = Math.abs(y[i + 1]! - x[i + 1]!);
    area += 0.5 * (e0 + e1) * dx;
  }
  return area;
}

export function computeGaussianNll(yTrue: Vector, mean: Vector, std: Vector): number {
  let total = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    const sd = Math.max(std[i]!, 1e-10);
    const v = sd * sd;
    total += 0.5 * (Math.log(2 * Math.PI * v) + (yTrue[i]! - mean[i]!) ** 2 / v);
  }
  return total / Math.max(yTrue.length, 1);
}

export function computeGaussianCrps(yTrue: Vector, mean: Vector, std: Vector): number {
  const invSqrtPi = 1 / Math.sqrt(Math.PI);
  let total = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    const sd = Math.max(std[i]!, 1e-10);
    const z = (yTrue[i]! - mean[i]!) / sd;
    total += sd * (z * (2 * normalCdf(z) - 1) + 2 * normalPdf(z) - invSqrtPi);
  }
  return total / Math.max(yTrue.length, 1);
}

export function evaluateUqMethod(
  yTrue: Vector,
  mean: Vector,
  std: Vector | null,
  lower: Vector | null,
  upper: Vector | null,
  alpha = 0.05,
): CalibrationScorecard {
  const zAlpha = normalQuantile(1 - 0.5 * alpha);
  const effStd =
    std ??
    lower!.map((lo, i) => Math.max((upper![i]! - lo) / (2 * zAlpha), 1e-10));
  const effLo = lower ?? mean.map((m, i) => m - zAlpha * effStd[i]!);
  const effHi = upper ?? mean.map((m, i) => m + zAlpha * effStd[i]!);

  const { nominalLevels, observedLevels } = computeCalibrationCurve(yTrue, mean, effStd);
  const mse =
    yTrue.reduce((acc, y, i) => acc + (y - mean[i]!) ** 2, 0) / Math.max(yTrue.length, 1);

  return {
    nominalCoverage: 1 - alpha,
    empiricalCoverage: computeEmpiricalCoverage(yTrue, effLo, effHi),
    meanIntervalWidth: computeMeanIntervalWidth(effLo, effHi),
    miscalibrationArea: computeMiscalibrationArea(nominalLevels, observedLevels),
    nll: computeGaussianNll(yTrue, mean, effStd),
    crps: computeGaussianCrps(yTrue, mean, effStd),
    rmse: Math.sqrt(mse),
    nominalLevels,
    observedLevels,
  };
}
