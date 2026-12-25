import { chi2Quantile, clampToBounds, cost, costGradient, jacobian } from './core';
import { computeFimAnalysis } from './fim';
import { minimize1D } from './optimizer';
import { extractContours } from './sampling';
import type { Bounds, CostGrid, ModelDefinition, Vector } from './types';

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

export interface NuisanceSliceResult {
  readonly nuisanceIndex: 0 | 1;
  readonly fixedVal: number;
  readonly nuisanceGrid: readonly number[];
  readonly deltaLoss: readonly number[];
  readonly conditionalNuisance: number;
  readonly conditionalDeltaLoss: number;
  readonly optimalNuisance: number;
  readonly optimalDeltaLoss: number;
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
 * Prediction Profile Likelihood L_PPL(q) = min_{theta: f(theta; t*) = q} L(theta)
 * computed smoothly by extracting the exact iso-prediction contour f(theta; t*) = q via
 * marching squares and refining the lowest-loss point with tangent-step + Newton projection.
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
  nGrid = 45,
): PredictionProfileResult {
  const qHat = model.predictAt(thetaHat, tStar);
  const minCost = cost(model, thetaHat, observationPoints, data, sigma);
  const [bx, by] = bounds;
  const spanX = Math.max(bx[1] - bx[0], 1e-9);
  const spanY = Math.max(by[1] - by[0], 1e-9);
  const threshold = wilksThreshold(confidence);
  const capCost = minCost + Math.max(threshold * 4.5, 7.5);

  const predGrid = samplePredictionGrid(model, tStar, bounds, 64);

  // Determine reachable q window within reasonable cost envelope around the optimum
  let qMin = qHat;
  let qMax = qHat;
  const resScan = 64;
  for (let row = 0; row < resScan; row += 1) {
    const ty = by[0] + (spanY * row) / (resScan - 1);
    for (let col = 0; col < resScan; col += 1) {
      const tx = bx[0] + (spanX * col) / (resScan - 1);
      const cVal = cost(model, [tx, ty], observationPoints, data, sigma);
      if (!Number.isFinite(cVal) || cVal > capCost) continue;
      const q = predGrid.values[row * resScan + col]!;
      if (Number.isFinite(q)) {
        if (q < qMin) qMin = q;
        if (q > qMax) qMax = q;
      }
    }
  }

  const span = Math.max(qMax - qMin, 0.08);
  const lo = Math.max(predGrid.minCost, qMin - 0.03 * span);
  const hi = Math.min(predGrid.maxCost, qMax + 0.03 * span);

  // Build qGrid containing qHat explicitly so Delta L_PPL(qHat) === 0 cleanly
  const halfLeft = Math.max(4, Math.round(((qHat - lo) / Math.max(hi - lo, 1e-9)) * (nGrid - 1)));
  const halfRight = Math.max(4, nGrid - 1 - halfLeft);
  const qGrid: number[] = [];
  for (let i = 0; i < halfLeft; i += 1) {
    qGrid.push(lo + ((qHat - lo) * i) / halfLeft);
  }
  qGrid.push(qHat);
  for (let i = 1; i <= halfRight; i += 1) {
    qGrid.push(qHat + ((hi - qHat) * i) / halfRight);
  }

  const hatSide = thetaHat[0] - thetaHat[1];
  const sameSidePenalty = (th: readonly [number, number]): number => {
    if (!model.exchangeSymmetric || Math.abs(hatSide) < 1e-5) return 0;
    return (th[0] - th[1]) * hatSide < 0 ? 1e-6 : 0;
  };

  /** Newton-project a point onto f(theta; t*) = qTarget inside bounds */
  const projectOntoIso = (
    start: readonly [number, number],
    qTarget: number,
  ): [number, number] => {
    let th: [number, number] = [start[0], start[1]];
    for (let it = 0; it < 8; it += 1) {
      const fVal = model.predictAt(th, tStar);
      const err = fVal - qTarget;
      if (Math.abs(err) < 1e-10) break;
      const j = jacobian(model, th, [tStar])[0]!;
      const j2 = j[0]! * j[0]! + j[1]! * j[1]!;
      if (j2 < 1e-14) break;
      const clamped = clampToBounds([th[0] - (err * j[0]!) / j2, th[1] - (err * j[1]!) / j2], bounds);
      th = [clamped[0]!, clamped[1]!];
    }
    return th;
  };

  /** Refine minimum along the exact contour f(theta; t*) = qTarget using tangent line search + projection */
  const refineAlongIso = (
    seed: readonly [number, number],
    qTarget: number,
  ): { th: [number, number]; c: number } => {
    let th = projectOntoIso(seed, qTarget);
    let bestC = cost(model, th, observationPoints, data, sigma);
    let stepScale = 0.06 * Math.min(spanX, spanY);

    for (let iter = 0; iter < 12; iter += 1) {
      const j = jacobian(model, th, [tStar])[0]!;
      const jNorm = Math.hypot(j[0]!, j[1]!);
      if (jNorm < 1e-12) break;
      const tx = -j[1]! / jNorm;
      const ty = j[0]! / jNorm;
      const g = costGradient(model, th, observationPoints, data, sigma);
      const gTan = g[0]! * tx + g[1]! * ty;
      if (Math.abs(gTan) < 1e-8) break;

      const dir = gTan > 0 ? -1 : 1;
      let improved = false;
      for (let bt = 0; bt < 8; bt += 1) {
        const s = dir * stepScale * 0.5 ** bt;
        const trial = clampToBounds([th[0] + s * tx, th[1] + s * ty], bounds);
        const proj = projectOntoIso([trial[0]!, trial[1]!], qTarget);
        if (Math.abs(model.predictAt(proj, tStar) - qTarget) > 1e-4 * span) continue;
        const cTrial = cost(model, proj, observationPoints, data, sigma);
        if (Number.isFinite(cTrial) && cTrial < bestC - 1e-11) {
          th = proj;
          bestC = cTrial;
          stepScale = Math.min(0.18 * Math.min(spanX, spanY), Math.abs(s) * 1.4);
          improved = true;
          break;
        }
      }
      if (!improved) {
        stepScale *= 0.35;
        if (stepScale < 1e-5 * Math.min(spanX, spanY)) break;
      }
    }
    return { th, c: bestC };
  };

  const levels = extractContours(predGrid, qGrid);
  const deltaCost: number[] = new Array<number>(qGrid.length).fill(Infinity);
  const optimalThetas: [number, number][] = Array.from({ length: qGrid.length }, () => [
    thetaHat[0],
    thetaHat[1],
  ]);

  const hatIdx = halfLeft;
  deltaCost[hatIdx] = 0;
  optimalThetas[hatIdx] = [thetaHat[0], thetaHat[1]];

  const feasTol = Math.min(5e-4, 2e-3 * span);

  const solveAtIndex = (k: number, neighborWarm: readonly [number, number] | null): [number, number] | null => {
    const qTarget = qGrid[k]!;
    const segs = levels[k]?.segments ?? [];

    // 1. Candidate from neighbor warm-start (numerical continuation along the active valley branch)
    let warmCand: { th: [number, number]; c: number } | null = null;
    if (neighborWarm) {
      const refWarm = refineAlongIso(neighborWarm, qTarget);
      if (Math.abs(model.predictAt(refWarm.th, tStar) - qTarget) <= feasTol && Number.isFinite(refWarm.c)) {
        warmCand = refWarm;
      }
    }

    // 2. Global contour seed across all marching-squares segments (guards against local traps)
    let globalCand: { th: [number, number]; c: number } | null = null;
    if (segs.length > 0) {
      let bestScore = Infinity;
      let bestSeed: [number, number] | null = null;
      for (const seg of segs) {
        const a = seg[0];
        const b = seg[1];
        const mid: readonly [number, number] = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
        for (const pt of [a, mid, b]) {
          const cVal = cost(model, pt, observationPoints, data, sigma);
          const score = cVal + sameSidePenalty(pt);
          if (Number.isFinite(score) && score < bestScore) {
            bestScore = score;
            bestSeed = [pt[0], pt[1]];
          }
        }
      }
      if (bestSeed) {
        const refGlobal = refineAlongIso(bestSeed, qTarget);
        if (Math.abs(model.predictAt(refGlobal.th, tStar) - qTarget) <= feasTol && Number.isFinite(refGlobal.c)) {
          globalCand = refGlobal;
        }
      }
    }

    // Prefer continuous neighbor branch unless global contour seed finds a strictly lower-loss branch
    let chosen: { th: [number, number]; c: number } | null = null;
    if (warmCand && globalCand) {
      chosen = warmCand.c <= globalCand.c + 1e-5 ? warmCand : globalCand;
    } else {
      chosen = warmCand ?? globalCand;
    }

    if (!chosen) return null;
    deltaCost[k] = Math.max(0, chosen.c - minCost);
    optimalThetas[k] = chosen.th;
    return chosen.th;
  };

  // Sweep outward from qHat -> right and qHat -> left with neighbor continuation warm-starting
  let warm: [number, number] | null = [thetaHat[0], thetaHat[1]];
  for (let k = hatIdx + 1; k < qGrid.length; k += 1) {
    warm = solveAtIndex(k, warm) ?? warm;
  }
  warm = [thetaHat[0], thetaHat[1]];
  for (let k = hatIdx - 1; k >= 0; k -= 1) {
    warm = solveAtIndex(k, warm) ?? warm;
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

/**
 * Evaluate the 1-D nuisance cross-section Delta L(theta_i = fixedVal, theta_-i) across bounds
 * to visualize the exact inner minimization step inside Parameter Profile Likelihood.
 */
export function computeNuisanceSlice(
  model: ModelDefinition,
  paramIndex: 0 | 1,
  fixedVal: number,
  thetaHat: readonly [number, number],
  minCost: number,
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  bounds: readonly [Bounds, Bounds],
  optimalNuisanceHint?: number,
  nPoints = 75,
): NuisanceSliceResult {
  const nuisanceIndex: 0 | 1 = paramIndex === 0 ? 1 : 0;
  const [nLo, nHi] = bounds[nuisanceIndex];
  const evalAt = (u: number): number => {
    const th: [number, number] = paramIndex === 0 ? [fixedVal, u] : [u, fixedVal];
    const c = cost(model, th, observationPoints, data, sigma);
    return Number.isFinite(c) ? Math.max(0, c - minCost) : NaN;
  };

  const count = Math.max(15, nPoints);
  const nuisanceGrid: number[] = [];
  const deltaLoss: number[] = [];
  for (let i = 0; i < count; i += 1) {
    const u = nLo + ((nHi - nLo) * i) / (count - 1);
    nuisanceGrid.push(u);
    deltaLoss.push(evalAt(u));
  }

  const conditionalNuisance = thetaHat[nuisanceIndex];
  const conditionalDeltaLoss = evalAt(conditionalNuisance);

  let optimalNuisance: number;
  let optimalDeltaLoss: number;
  if (optimalNuisanceHint !== undefined && Number.isFinite(optimalNuisanceHint)) {
    optimalNuisance = Math.min(nHi, Math.max(nLo, optimalNuisanceHint));
    optimalDeltaLoss = evalAt(optimalNuisance);
  } else {
    const minRes = minimize1D(
      (u) => {
        const th: [number, number] = paramIndex === 0 ? [fixedVal, u] : [u, fixedVal];
        return cost(model, th, observationPoints, data, sigma);
      },
      nLo,
      nHi,
      conditionalNuisance,
      1e-6,
      40,
    );
    optimalNuisance = minRes.x;
    optimalDeltaLoss = Math.max(0, minRes.f - minCost);
  }

  return {
    nuisanceIndex,
    fixedVal,
    nuisanceGrid,
    deltaLoss,
    conditionalNuisance,
    conditionalDeltaLoss,
    optimalNuisance,
    optimalDeltaLoss,
  };
}

/**
 * Sample the scalar prediction surface f(t*; theta_1, theta_2) on a 2-D grid
 * so marching squares (`extractContours`) can draw exact iso-prediction curves f(t*; theta) = q.
 */
export function samplePredictionGrid(
  model: ModelDefinition,
  tStar: number,
  bounds: readonly [Bounds, Bounds],
  resolution = 48,
): CostGrid {
  const [bx, by] = bounds;
  const values = new Float64Array(resolution * resolution);
  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let row = 0; row < resolution; row += 1) {
    const ty = by[0] + ((by[1] - by[0]) * row) / (resolution - 1);
    for (let col = 0; col < resolution; col += 1) {
      const tx = bx[0] + ((bx[1] - bx[0]) * col) / (resolution - 1);
      const val = model.predictAt([tx, ty], tStar);
      values[row * resolution + col] = val;
      if (Number.isFinite(val)) {
        if (val < minVal) minVal = val;
        if (val > maxVal) maxVal = val;
      }
    }
  }

  return { resolution, bounds, values, minCost: minVal, maxCost: maxVal };
}
