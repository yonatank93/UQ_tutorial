import { normalQuantile } from './core';
import type { Vector } from './types';

export type DistanceMetricKind = 'knn' | 'mahalanobis' | 'rbf-kernel';

export interface CalibratedDistanceModel {
  readonly metric: DistanceMetricKind;
  readonly k: number;
  readonly rbfLengthScale: number;
  readonly featMean: number;
  readonly featStd: number;
  readonly xTrainStd: readonly number[];
  readonly sigma0: number;
  readonly slope: number;
}

export interface DistanceUqPrediction {
  readonly xEval: readonly number[];
  readonly mean: readonly number[];
  readonly rawDistance: readonly number[];
  readonly calibratedStd: readonly number[];
  readonly lower: readonly number[];
  readonly upper: readonly number[];
}

export function computeFeatureDistances(
  xTrain: Vector,
  xEval: Vector,
  metric: DistanceMetricKind,
  k = 3,
  rbfLengthScale = 0.6,
): { featMean: number; featStd: number; xTrainStd: number[]; distances: number[] } {
  const n = Math.max(1, xTrain.length);
  const featMean = xTrain.reduce((a, v) => a + v, 0) / n;
  const rawStd = Math.sqrt(xTrain.reduce((a, v) => a + (v - featMean) ** 2, 0) / n);
  const featStd = rawStd > 1e-12 ? rawStd : 1;
  const xTrainStd = xTrain.map((v) => (v - featMean) / featStd);
  const kEff = Math.min(Math.max(1, k), xTrainStd.length);
  const ls = Math.max(rbfLengthScale, 1e-4);

  const distances = xEval.map((x) => {
    const xs = (x - featMean) / featStd;
    if (metric === 'mahalanobis') {
      return Math.abs(xs);
    }
    const dAll = xTrainStd.map((xt) => Math.abs(xs - xt));
    if (metric === 'knn') {
      dAll.sort((a, b) => a - b);
      let s = 0;
      for (let i = 0; i < kEff; i += 1) s += dAll[i]!;
      return s / kEff;
    }
    // RBF kernel similarity distance sqrt(1 - max_i k(x*, x_i))
    let maxSim = 0;
    for (const d of dAll) {
      const sim = Math.exp(-0.5 * (d / ls) ** 2);
      if (sim > maxSim) maxSim = sim;
    }
    return Math.sqrt(Math.max(0, 1 - maxSim));
  });

  return { featMean, featStd, xTrainStd, distances };
}

/**
 * Calibrate raw feature-space distance d(x*) -> sigma(d) = sqrt(sigma0^2 + (slope * d)^2)
 * via grid + coordinate search minimizing Gaussian NLL on calibration residuals.
 */
export function fitCalibratedDistanceUq(
  xTrain: Vector,
  xCal: Vector,
  absResidualsCal: Vector,
  metric: DistanceMetricKind = 'knn',
  k = 3,
  rbfLengthScale = 0.6,
): CalibratedDistanceModel {
  const { featMean, featStd, xTrainStd, distances: dCal } = computeFeatureDistances(
    xTrain,
    xCal,
    metric,
    k,
    rbfLengthScale,
  );

  const err2 = absResidualsCal.map((e) => e * e);
  const rms = Math.max(
    1e-4,
    Math.sqrt(err2.reduce((a, v) => a + v, 0) / Math.max(err2.length, 1)),
  );

  const nll = (s0: number, sl: number): number => {
    let total = 0;
    for (let i = 0; i < dCal.length; i += 1) {
      const v = Math.max(1e-10, s0 * s0 + (sl * dCal[i]!) ** 2);
      total += 0.5 * (Math.log(2 * Math.PI * v) + err2[i]! / v);
    }
    return total / Math.max(dCal.length, 1);
  };

  let bestS0 = rms;
  let bestSl = 0;
  let bestObj = nll(bestS0, bestSl);

  // Coarse 2-D log grid search (fast: 15 x 15 = 225 evals)
  for (let i = 0; i < 15; i += 1) {
    const s0 = rms * Math.pow(10, -0.9 + (1.4 * i) / 14);
    for (let j = 0; j < 15; j += 1) {
      const sl = j === 0 ? 0 : rms * Math.pow(10, -1.2 + (2.4 * j) / 14);
      const val = nll(s0, sl);
      if (val < bestObj) {
        bestObj = val;
        bestS0 = s0;
        bestSl = sl;
      }
    }
  }

  // Local refinement
  let stepS0 = bestS0 * 0.25;
  let stepSl = Math.max(bestSl * 0.25, rms * 0.05);
  for (let iter = 0; iter < 18; iter += 1) {
    for (const [ds0, dsl] of [
      [stepS0, 0],
      [-stepS0, 0],
      [0, stepSl],
      [0, -stepSl],
    ] as const) {
      const ns0 = Math.max(1e-4, bestS0 + ds0);
      const nsl = Math.max(0, bestSl + dsl);
      const val = nll(ns0, nsl);
      if (val < bestObj) {
        bestObj = val;
        bestS0 = ns0;
        bestSl = nsl;
      }
    }
    stepS0 *= 0.72;
    stepSl *= 0.72;
  }

  return {
    metric,
    k,
    rbfLengthScale,
    featMean,
    featStd,
    xTrainStd,
    sigma0: bestS0,
    slope: bestSl,
  };
}

export function predictDistanceUq(
  model: CalibratedDistanceModel,
  xTrain: Vector,
  xEval: Vector,
  yPredEval: Vector,
  confidence = 0.95,
): DistanceUqPrediction {
  const { distances } = computeFeatureDistances(
    xTrain,
    xEval,
    model.metric,
    model.k,
    model.rbfLengthScale,
  );
  const z = normalQuantile(0.5 + 0.5 * confidence);
  const calibratedStd = distances.map((d) =>
    Math.sqrt(model.sigma0 * model.sigma0 + (model.slope * d) ** 2),
  );
  const lower = yPredEval.map((mu, i) => mu - z * calibratedStd[i]!);
  const upper = yPredEval.map((mu, i) => mu + z * calibratedStd[i]!);
  return {
    xEval: [...xEval],
    mean: [...yPredEval],
    rawDistance: distances,
    calibratedStd,
    lower,
    upper,
  };
}
