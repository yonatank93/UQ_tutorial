import { chi2Quantile, cost } from './core';
import { computeFimAnalysis } from './fim';
import { minimize1D } from './optimizer';
import type { Bounds, ModelDefinition, Vector } from './types';

export type IdentifiabilityClass =
  | 'identifiable'
  | 'practically-unidentifiable'
  | 'structurally-unidentifiable';

export interface ParameterProfileResult {
  readonly paramIndex: 0 | 1;
  readonly thetaHat: [number, number];
  readonly minCost: number;
  readonly grid: readonly number[];
  readonly deltaCost: readonly number[];
  readonly quadraticDeltaCost: readonly number[];
  readonly nuisancePath: readonly (readonly [number, number])[];
  readonly thresholdDeltaCost: number;
  readonly confidence: number;
  readonly ciLower: number | null;
  readonly ciUpper: number | null;
  readonly identifiability: IdentifiabilityClass;
}

export interface PredictionProfileResult {
  readonly tStar: number;
  readonly qHat: number;
  readonly qGrid: readonly number[];
  readonly deltaCost: readonly number[];
  readonly optimalThetas: readonly (readonly [number, number])[];
  readonly thresholdDeltaCost: number;
  readonly confidence: number;
  readonly ciLower: number | null;
  readonly ciUpper: number | null;
}

export function wilksThreshold(confidence = 0.95): number {
  return 0.5 * chi2Quantile(confidence, 1);
}

function findCrossings(
  grid: readonly number[],
  deltaCost: readonly number[],
  centerVal: number,
  threshold: number,
): [number | null, number | null] {
  let centerIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < grid.length; i += 1) {
    const d = Math.abs(grid[i]! - centerVal);
    if (d < bestDist) {
      bestDist = d;
      centerIdx = i;
    }
  }

  let ciLower: number | null = null;
  for (let i = centerIdx; i > 0; i -= 1) {
    const yc = deltaCost[i]!;
    const yp = deltaCost[i - 1]!;
    if (yc <= threshold && yp > threshold) {
      const frac = (threshold - yc) / Math.max(yp - yc, 1e-12);
      ciLower = grid[i]! + frac * (grid[i - 1]! - grid[i]!);
      break;
    }
  }

  let ciUpper: number | null = null;
  for (let i = centerIdx; i < grid.length - 1; i += 1) {
    const yc = deltaCost[i]!;
    const yn = deltaCost[i + 1]!;
    if (yc <= threshold && yn > threshold) {
      const frac = (threshold - yc) / Math.max(yn - yc, 1e-12);
      ciUpper = grid[i]! + frac * (grid[i + 1]! - grid[i]!);
      break;
    }
  }

  return [ciLower, ciUpper];
}

export function computeParameterProfile(
  model: ModelDefinition,
  paramIndex: 0 | 1,
  thetaHat: readonly [number, number],
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  bounds: readonly [Bounds, Bounds],
  confidence = 0.95,
  nGrid = 55,
): ParameterProfileResult {
  const [lo, hi] = bounds[paramIndex];
  const otherIdx: 0 | 1 = paramIndex === 0 ? 1 : 0;
  const [otherLo, otherHi] = bounds[otherIdx];
  const center = thetaHat[paramIndex];

  const halfN = Math.max(10, Math.floor(nGrid / 2));
  const rawGrid: number[] = [];
  for (let i = 0; i < halfN; i += 1) rawGrid.push(lo + ((center - lo) * i) / halfN);
  rawGrid.push(center);
  for (let i = 1; i <= halfN; i += 1) rawGrid.push(center + ((hi - center) * i) / halfN);

  const n = rawGrid.length;
  const profCosts = new Array<number>(n).fill(0);
  const nuisancePath: [number, number][] = new Array(n);
  const centerIdx = halfN;

  const solveAt = (fixedVal: number, warm: number): { c: number; pt: [number, number] } => {
    const res = minimize1D(
      (u) => {
        const th: [number, number] = paramIndex === 0 ? [fixedVal, u] : [u, fixedVal];
        return cost(model, th, observationPoints, data, sigma);
      },
      otherLo,
      otherHi,
      warm,
      1e-6,
      45,
    );
    const pt: [number, number] = paramIndex === 0 ? [fixedVal, res.x] : [res.x, fixedVal];
    return { c: res.f, pt };
  };

  let warm = thetaHat[otherIdx];
  for (let i = centerIdx; i < n; i += 1) {
    const s = solveAt(rawGrid[i]!, warm);
    profCosts[i] = s.c;
    nuisancePath[i] = s.pt;
    warm = s.pt[otherIdx];
  }
  warm = nuisancePath[centerIdx]![otherIdx];
  for (let i = centerIdx - 1; i >= 0; i -= 1) {
    const s = solveAt(rawGrid[i]!, warm);
    profCosts[i] = s.c;
    nuisancePath[i] = s.pt;
    warm = s.pt[otherIdx];
  }

  let refMin = cost(model, thetaHat, observationPoints, data, sigma);
  for (const cVal of profCosts) {
    if (cVal < refMin) refMin = cVal;
  }
  const deltaCost = profCosts.map((cVal) => Math.max(0, cVal - refMin));

  const fim = computeFimAnalysis(model, thetaHat, observationPoints, sigma);
  const margSd = fim.marginalStd[paramIndex];
  const quadraticDeltaCost = rawGrid.map((val) =>
    Number.isFinite(margSd) && margSd > 0 ? 0.5 * ((val - center) / margSd) ** 2 : 0,
  );

  const threshold = wilksThreshold(confidence);
  const [ciLower, ciUpper] = findCrossings(rawGrid, deltaCost, center, threshold);
  const maxDc = Math.max(...deltaCost);
  let identifiability: IdentifiabilityClass = 'identifiable';
  if (maxDc < 1e-3 * Math.max(threshold, 1)) {
    identifiability = 'structurally-unidentifiable';
  } else if (ciLower === null || ciUpper === null) {
    identifiability = 'practically-unidentifiable';
  }

  return {
    paramIndex,
    thetaHat: [thetaHat[0], thetaHat[1]],
    minCost: refMin,
    grid: rawGrid,
    deltaCost,
    quadraticDeltaCost,
    nuisancePath,
    thresholdDeltaCost: threshold,
    confidence,
    ciLower,
    ciUpper,
    identifiability,
  };
}

/**
 * Prediction Profile Likelihood C_PPL(q) = min_{theta: f(theta; t*) = q} C(theta)
 * computed robustly on a fine 2-D contour-binned envelope + local refinement.
 */
export function computePredictionProfile(
  model: ModelDefinition,
  tStar: number,
  thetaHat: readonly [number, number],
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  bounds: readonly [Bounds, Bounds],
  confidence = 0.95,
  nGrid = 33,
): PredictionProfileResult {
  const qHat = model.predictAt(thetaHat, tStar);
  const minCost = cost(model, thetaHat, observationPoints, data, sigma);
  const [bx, by] = bounds;

  // Sample dense 2-D domain to find reachable prediction range and exact lower envelope of C(theta) vs f(theta; t*)
  const res = 72;
  const pts: { q: number; c: number; th: [number, number] }[] = [];
  let qMin = qHat;
  let qMax = qHat;
  const threshold = wilksThreshold(confidence);
  const capCost = minCost + Math.max(threshold * 4.0, 6.0);

  for (let i = 0; i < res; i += 1) {
    const t1 = bx[0] + ((bx[1] - bx[0]) * i) / (res - 1);
    for (let j = 0; j < res; j += 1) {
      const t2 = by[0] + ((by[1] - by[0]) * j) / (res - 1);
      const cVal = cost(model, [t1, t2], observationPoints, data, sigma);
      if (!Number.isFinite(cVal) || cVal > capCost) continue;
      const q = model.predictAt([t1, t2], tStar);
      pts.push({ q, c: cVal, th: [t1, t2] });
      if (q < qMin) qMin = q;
      if (q > qMax) qMax = q;
    }
  }

  const span = Math.max(qMax - qMin, 0.1);
  const lo = qMin - 0.03 * span;
  const hi = qMax + 0.03 * span;
  const qGrid: number[] = [];
  const deltaCost: number[] = [];
  const optimalThetas: [number, number][] = [];
  const binHalf = (hi - lo) / (nGrid - 1);

  for (let k = 0; k < nGrid; k += 1) {
    const qTarget = lo + ((hi - lo) * k) / (nGrid - 1);
    qGrid.push(qTarget);

    // Best grid seed near qTarget, refined with penalty objective C(theta) + w * (f(theta; t*) - q)^2
    let bestC = Infinity;
    let bestTh: [number, number] = [thetaHat[0], thetaHat[1]];
    for (const p of pts) {
      if (Math.abs(p.q - qTarget) <= 1.2 * binHalf && p.c < bestC) {
        bestC = p.c;
        bestTh = p.th;
      }
    }
    if (Number.isFinite(bestC)) {
      // Quick coordinate polish holding f(theta; t*) ~= qTarget
      const penalty = 2500 / Math.max(span * span, 1e-4);
      const obj = (th: [number, number]) => {
        const dq = model.predictAt(th, tStar) - qTarget;
        return cost(model, th, observationPoints, data, sigma) + penalty * dq * dq;
      };
      let curTh: [number, number] = [bestTh[0], bestTh[1]];
      for (let step = 0; step < 3; step += 1) {
        const r0 = minimize1D(
          (x) => obj([x, curTh[1]]),
          Math.max(bx[0], curTh[0] - 0.15 * (bx[1] - bx[0])),
          Math.min(bx[1], curTh[0] + 0.15 * (bx[1] - bx[0])),
          curTh[0],
          1e-5,
          20,
        );
        curTh = [r0.x, curTh[1]];
        const r1 = minimize1D(
          (y) => obj([curTh[0], y]),
          Math.max(by[0], curTh[1] - 0.15 * (by[1] - by[0])),
          Math.min(by[1], curTh[1] + 0.15 * (by[1] - by[0])),
          curTh[1],
          1e-5,
          20,
        );
        curTh = [curTh[0], r1.x];
      }
      const err = Math.abs(model.predictAt(curTh, tStar) - qTarget);
      if (err < 0.08 * span) {
        bestC = cost(model, curTh, observationPoints, data, sigma);
        bestTh = curTh;
      }
    }
    deltaCost.push(Number.isFinite(bestC) ? Math.max(0, bestC - minCost) : Infinity);
    optimalThetas.push(bestTh);
  }

  const [ciLower, ciUpper] = findCrossings(qGrid, deltaCost, qHat, threshold);

  return {
    tStar,
    qHat,
    qGrid,
    deltaCost,
    optimalThetas,
    thresholdDeltaCost: threshold,
    confidence,
    ciLower,
    ciUpper,
  };
}
