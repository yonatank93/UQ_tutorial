import {
  clampToBounds,
  cost,
  costGradient,
  fisherInformation,
  getDefaultParameterBounds,
  norm,
  predict,
  whiten,
} from './core';
import type { Bounds, ModelDefinition, OptimumResult, Vector } from './types';

function solve2x2(
  a00: number,
  a01: number,
  a10: number,
  a11: number,
  b0: number,
  b1: number,
): [number, number] | null {
  const det = a00 * a11 - a01 * a10;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-18) return null;
  return [(a11 * b0 - a01 * b1) / det, (-a10 * b0 + a00 * b1) / det];
}

/**
 * Box-projected Levenberg–Marquardt refinement from a single 2-D starting point.
 * Stable everywhere including singular fold lines (theta_1 = theta_2).
 */
export function refineLevenbergMarquardt2D(
  model: ModelDefinition,
  start: readonly [number, number],
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  bounds: readonly [Bounds, Bounds],
  maxIter = 80,
): { theta: [number, number]; cost: number; iterations: number } {
  const clamped = clampToBounds(start, bounds);
  let theta: [number, number] = [clamped[0]!, clamped[1]!];
  let currCost = cost(model, theta, observationPoints, data, sigma);
  let lambda = 1e-3;
  let iters = 0;

  for (let k = 0; k < maxIter; k += 1) {
    iters = k + 1;
    const grad = costGradient(model, theta, observationPoints, data, sigma);
    const g0 = grad[0]!;
    const g1 = grad[1]!;
    if (Math.hypot(g0, g1) < 1e-10) break;

    const fim = fisherInformation(model, theta, observationPoints, sigma);
    const h00 = fim[0]![0]!;
    const h01 = fim[0]![1]!;
    const h11 = fim[1]![1]!;

    let accepted = false;
    for (let trial = 0; trial < 14; trial += 1) {
      const damp = lambda * Math.max(1, 0.5 * (h00 + h11));
      const step = solve2x2(h00 + damp, h01, h01, h11 + damp, -g0, -g1);
      if (!step) {
        lambda *= 10;
        continue;
      }
      const cand = clampToBounds([theta[0] + step[0], theta[1] + step[1]], bounds);
      const candTheta: [number, number] = [cand[0]!, cand[1]!];
      const candCost = cost(model, candTheta, observationPoints, data, sigma);
      if (Number.isFinite(candCost) && candCost < currCost) {
        const move = Math.hypot(candTheta[0] - theta[0], candTheta[1] - theta[1]);
        const improvement = currCost - candCost;
        theta = candTheta;
        currCost = candCost;
        lambda = Math.max(1e-9, lambda * 0.35);
        accepted = true;
        if (move < 1e-10 && improvement < 1e-13) {
          return { theta, cost: currCost, iterations: iters };
        }
        break;
      }
      lambda = Math.min(1e9, lambda * 5);
    }
    if (!accepted) break;
  }
  return { theta, cost: currCost, iterations: iters };
}

/**
 * Grid-seeded box-projected LM solver for 2-parameter models.
 * Checks interior seeds, domain boundaries, and symmetry fold (when applicable).
 */
export function findBestFit(
  model: ModelDefinition,
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  boundsOverride?: readonly [Bounds, Bounds],
  seedHint?: readonly [number, number],
): OptimumResult {
  const bounds = boundsOverride ?? getDefaultParameterBounds(model);
  const [b0, b1] = bounds;
  const seeds: [number, number][] = [];

  if (seedHint) {
    const c = clampToBounds(seedHint, bounds);
    seeds.push([c[0]!, c[1]!]);
  } else {
    const res = 7;
    const candidates: { c: number; pt: [number, number] }[] = [];
    for (let i = 0; i < res; i += 1) {
      const x = b0[0] + ((b0[1] - b0[0]) * i) / (res - 1);
      for (let j = 0; j < res; j += 1) {
        const y = b1[0] + ((b1[1] - b1[0]) * j) / (res - 1);
        const pt: [number, number] = [x, y];
        const cVal = cost(model, pt, observationPoints, data, sigma);
        if (Number.isFinite(cVal)) candidates.push({ c: cVal, pt });
      }
    }
    candidates.sort((a, b) => a.c - b.c);
    for (let i = 0; i < Math.min(5, candidates.length); i += 1) {
      seeds.push(candidates[i]!.pt);
    }
  }

  let best = refineLevenbergMarquardt2D(
    model,
    seeds[0] ?? [0.5 * (b0[0] + b0[1]), 0.5 * (b1[0] + b1[1])],
    observationPoints,
    data,
    sigma,
    bounds,
  );
  for (let i = 1; i < seeds.length; i += 1) {
    const cand = refineLevenbergMarquardt2D(model, seeds[i]!, observationPoints, data, sigma, bounds);
    if (cand.cost < best.cost) best = cand;
  }

  // Canonicalize exchange-symmetric models to theta_1 <= theta_2 as primary optimum
  let primary: [number, number] = [...best.theta];
  const equivalentOptima: [number, number][] = [];
  if (model.exchangeSymmetric) {
    const swapped: [number, number] = [primary[1], primary[0]];
    const swappedInBounds =
      swapped[0] >= b0[0] - 1e-9 &&
      swapped[0] <= b0[1] + 1e-9 &&
      swapped[1] >= b1[0] - 1e-9 &&
      swapped[1] <= b1[1] + 1e-9;
    if (swappedInBounds && primary[0] > primary[1]) {
      primary = [
        Math.min(b0[1], Math.max(b0[0], swapped[0])),
        Math.min(b1[1], Math.max(b1[0], swapped[1])),
      ];
    }
    equivalentOptima.push(primary);
    const twin: [number, number] = [primary[1], primary[0]];
    if (
      Math.hypot(twin[0] - primary[0], twin[1] - primary[1]) > 1e-4 &&
      twin[0] >= b0[0] - 1e-9 &&
      twin[0] <= b0[1] + 1e-9 &&
      twin[1] >= b1[0] - 1e-9 &&
      twin[1] <= b1[1] + 1e-9
    ) {
      equivalentOptima.push([
        Math.min(b0[1], Math.max(b0[0], twin[0])),
        Math.min(b1[1], Math.max(b1[0], twin[1])),
      ]);
    }
  } else {
    equivalentOptima.push(primary);
  }

  const pred = predict(model, primary, observationPoints);
  const wPred = whiten(pred, sigma);
  const grad = costGradient(model, primary, observationPoints, data, sigma);
  const eps = 1e-5;
  const isBoundary =
    primary[0] <= b0[0] + eps ||
    primary[0] >= b0[1] - eps ||
    primary[1] <= b1[0] + eps ||
    primary[1] >= b1[1] - eps;

  return {
    theta: primary,
    equivalentOptima,
    prediction: pred,
    whitenedPrediction: wPred,
    cost: cost(model, primary, observationPoints, data, sigma),
    gradientNorm: norm(grad),
    isBoundary,
    iterations: best.iterations,
  };
}

/** 1-D derivative-free golden-section + parabolic minimizer on [lo, hi] */
export function minimize1D(
  fn: (x: number) => number,
  lo: number,
  hi: number,
  warmStart?: number,
  tol = 1e-7,
  maxIter = 60,
): { x: number; f: number } {
  // Coarse scan to avoid local traps in curved valleys
  const nScan = 15;
  let bestX = warmStart !== undefined ? Math.min(hi, Math.max(lo, warmStart)) : 0.5 * (lo + hi);
  let bestF = fn(bestX);
  for (let i = 0; i <= nScan; i += 1) {
    const x = lo + ((hi - lo) * i) / nScan;
    const f = fn(x);
    if (f < bestF) {
      bestF = f;
      bestX = x;
    }
  }

  const halfStep = (hi - lo) / nScan;
  let a = Math.max(lo, bestX - halfStep);
  let b = Math.min(hi, bestX + halfStep);
  const invPhi = (Math.sqrt(5) - 1) / 2;
  let c = b - invPhi * (b - a);
  let d = a + invPhi * (b - a);
  let fc = fn(c);
  let fd = fn(d);

  for (let i = 0; i < maxIter && b - a > tol; i += 1) {
    if (fc < fd) {
      b = d;
      d = c;
      fd = fc;
      c = b - invPhi * (b - a);
      fc = fn(c);
    } else {
      a = c;
      c = d;
      fc = fd;
      d = a + invPhi * (b - a);
      fd = fn(d);
    }
  }
  const mid = 0.5 * (a + b);
  const fMid = fn(mid);
  if (fMid < bestF) return { x: mid, f: fMid };
  return { x: bestX, f: bestF };
}
