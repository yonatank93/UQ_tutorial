import {
  chi2Quantile,
  clampToBounds,
  cost,
  costGradient,
  fisherInformation,
  jacobian,
  normalQuantile,
  predict,
  symmetric2x2Eigen,
} from './core';
import type { Bounds, CostGrid, Eigen2x2Result, ModelDefinition, Vector } from './types';

export type ConditioningStatus = 'well-conditioned' | 'ill-conditioned' | 'singular';

export interface FimAnalysisResult {
  readonly theta: [number, number];
  readonly fim: readonly [readonly [number, number], readonly [number, number]];
  readonly covariance: readonly [readonly [number, number], readonly [number, number]];
  readonly eigen: Eigen2x2Result;
  readonly conditionNumber: number;
  readonly status: ConditioningStatus;
  readonly conditionalStd: readonly [number, number];
  readonly marginalStd: readonly [number, number];
  /** Parameter correlation rho_12 = Cov_12 / sqrt(Cov_11 * Cov_22) */
  readonly correlation: number;
}

export interface PrincipalAxisSlicesResult {
  /** Dimensionless local FIM sigma-units u in [-uMax, uMax] */
  readonly uGrid: readonly number[];
  /** Universal local quadratic reference: 0.5 * u^2 */
  readonly quadraticDeltaCost: readonly number[];
  /** Exact nonlinear Delta C along stiff eigenvector v1 (NaN outside safe parameter domain) */
  readonly stiffDeltaCost: readonly number[];
  /** Exact nonlinear Delta C along sloppy eigenvector v2 (NaN outside safe parameter domain) */
  readonly sloppyDeltaCost: readonly number[];
}

export interface DeltaEigenDecompositionResult {
  readonly tEval: readonly number[];
  readonly stiffStd: readonly number[];
  readonly sloppyStd: readonly number[];
  readonly epistemicStd: readonly number[];
  /** Fraction of epistemic variance attributable to the sloppy eigenvector v2 */
  readonly sloppyVarianceShare: readonly number[];
}

export interface LaplacePriorSweepResult {
  readonly sigma0Grid: readonly number[];
  readonly stiffPosteriorStd: readonly number[];
  readonly sloppyPosteriorStd: readonly number[];
  readonly stiffDataLimit: number;
  readonly sloppyDataLimit: number;
}

export interface DeltaBandResult {
  readonly tEval: readonly number[];
  readonly mean: readonly number[];
  readonly epistemicStd: readonly number[];
  readonly totalStd: readonly number[];
  readonly confLower: readonly number[];
  readonly confUpper: readonly number[];
  readonly predLower: readonly number[];
  readonly predUpper: readonly number[];
}

export interface LaplaceResult {
  readonly thetaMap: [number, number];
  readonly fimAtMap: readonly [readonly [number, number], readonly [number, number]];
  readonly posteriorPrecision: readonly [readonly [number, number], readonly [number, number]];
  readonly posteriorCov: readonly [readonly [number, number], readonly [number, number]];
  readonly marginalStd: readonly [number, number];
}

export function computeFimAnalysis(
  model: ModelDefinition,
  theta: readonly [number, number],
  observationPoints: Vector,
  sigma: Vector,
  singularTol = 1e-10,
): FimAnalysisResult {
  const g = fisherInformation(model, theta, observationPoints, sigma);
  const g00 = g[0]![0]!;
  const g01 = 0.5 * (g[0]![1]! + g[1]![0]!);
  const g11 = g[1]![1]!;
  const fim: readonly [readonly [number, number], readonly [number, number]] = [
    [g00, g01],
    [g01, g11],
  ];
  const eigen = symmetric2x2Eigen(fim);
  const l1 = Math.max(0, eigen.eigenvalues[0]);
  const l2 = Math.max(0, eigen.eigenvalues[1]);
  const cutoff = Math.max(singularTol, singularTol * l1);

  let status: ConditioningStatus = 'well-conditioned';
  let conditionNumber = Infinity;
  if (l1 <= singularTol || l2 <= cutoff) {
    status = 'singular';
  } else {
    conditionNumber = l1 / l2;
    status = conditionNumber > 1e4 ? 'ill-conditioned' : 'well-conditioned';
  }

  const inv1 = l1 > cutoff ? 1 / l1 : 0;
  const inv2 = l2 > cutoff ? 1 / l2 : 0;
  const [v1, v2] = eigen.eigenvectors;
  const c00 = inv1 * v1[0] * v1[0] + inv2 * v2[0] * v2[0];
  const c01 = inv1 * v1[0] * v1[1] + inv2 * v2[0] * v2[1];
  const c11 = inv1 * v1[1] * v1[1] + inv2 * v2[1] * v2[1];

  const condStd0 = g00 > cutoff ? 1 / Math.sqrt(g00) : Infinity;
  const condStd1 = g11 > cutoff ? 1 / Math.sqrt(g11) : Infinity;
  const margStd0 = status === 'singular' ? Infinity : Math.sqrt(Math.max(0, c00));
  const margStd1 = status === 'singular' ? Infinity : Math.sqrt(Math.max(0, c11));
  const denomCorr = margStd0 * margStd1;
  const correlation =
    status === 'singular' || !Number.isFinite(denomCorr) || denomCorr <= 1e-15
      ? 0
      : Math.max(-1, Math.min(1, c01 / denomCorr));

  return {
    theta: [theta[0], theta[1]],
    fim,
    covariance: [
      [c00, c01],
      [c01, c11],
    ],
    eigen,
    conditionNumber,
    status,
    conditionalStd: [condStd0, condStd1],
    marginalStd: [margStd0, margStd1],
    correlation,
  };
}

export function computeFimEllipse(
  center: readonly [number, number],
  precision: readonly [readonly [number, number], readonly [number, number]],
  deltaC: number,
  nPoints = 120,
  singularTol = 1e-10,
): readonly (readonly [number, number])[] {
  const eigen = symmetric2x2Eigen(precision);
  const l1 = eigen.eigenvalues[0];
  const l2 = eigen.eigenvalues[1];
  if (l1 <= singularTol || l2 <= Math.max(singularTol, singularTol * l1)) {
    return [];
  }
  const a1 = Math.sqrt((2 * deltaC) / l1);
  const a2 = Math.sqrt((2 * deltaC) / l2);
  const [v1, v2] = eigen.eigenvectors;
  const pts: [number, number][] = [];
  for (let i = 0; i <= nPoints; i += 1) {
    const phi = (2 * Math.PI * i) / nPoints;
    const x1 = a1 * Math.cos(phi);
    const x2 = a2 * Math.sin(phi);
    pts.push([
      center[0] + x1 * v1[0] + x2 * v2[0],
      center[1] + x1 * v1[1] + x2 * v2[1],
    ]);
  }
  return pts;
}

export function computeDeltaMethodBand(
  model: ModelDefinition,
  theta: readonly [number, number],
  covariance: readonly [readonly [number, number], readonly [number, number]],
  tEval: Vector,
  sigmaObs: number,
  confidence = 0.95,
): DeltaBandResult {
  const mean = predict(model, theta, tEval);
  const J = jacobian(model, theta, tEval);
  const z = normalQuantile(0.5 + 0.5 * confidence);
  const c00 = covariance[0][0];
  const c01 = covariance[0][1];
  const c11 = covariance[1][1];
  const obsVar = sigmaObs * sigmaObs;

  const epistemicStd: number[] = [];
  const totalStd: number[] = [];
  const confLower: number[] = [];
  const confUpper: number[] = [];
  const predLower: number[] = [];
  const predUpper: number[] = [];

  for (let i = 0; i < tEval.length; i += 1) {
    const j0 = J[i]![0]!;
    const j1 = J[i]![1]!;
    const epVar = Math.max(0, j0 * j0 * c00 + 2 * j0 * j1 * c01 + j1 * j1 * c11);
    const epSd = Math.sqrt(epVar);
    const totSd = Math.sqrt(epVar + obsVar);
    const mu = mean[i]!;
    epistemicStd.push(epSd);
    totalStd.push(totSd);
    confLower.push(mu - z * epSd);
    confUpper.push(mu + z * epSd);
    predLower.push(mu - z * totSd);
    predUpper.push(mu + z * totSd);
  }

  return { tEval: [...tEval], mean, epistemicStd, totalStd, confLower, confUpper, predLower, predUpper };
}

export function computeLaplaceApproximation(
  model: ModelDefinition,
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  bounds: readonly [Bounds, Bounds],
  priorMean: readonly [number, number],
  priorStd: number,
  startTheta: readonly [number, number],
): LaplaceResult {
  const safeStd = Math.max(priorStd, 0.05);
  const p0 = 1 / (safeStd * safeStd);

  const negLogPost = (th: readonly [number, number]) => {
    const d0 = th[0] - priorMean[0];
    const d1 = th[1] - priorMean[1];
    return cost(model, th, observationPoints, data, sigma) + 0.5 * p0 * (d0 * d0 + d1 * d1);
  };

  let theta: [number, number] = [startTheta[0], startTheta[1]];
  let currObj = negLogPost(theta);
  let lambda = 1e-3;

  for (let k = 0; k < 70; k += 1) {
    const g = costGradient(model, theta, observationPoints, data, sigma);
    const g0 = g[0]! + p0 * (theta[0] - priorMean[0]);
    const g1 = g[1]! + p0 * (theta[1] - priorMean[1]);
    if (Math.hypot(g0, g1) < 1e-9) break;

    const fim = fisherInformation(model, theta, observationPoints, sigma);
    const h00 = fim[0]![0]! + p0;
    const h01 = fim[0]![1]!;
    const h11 = fim[1]![1]! + p0;

    let accepted = false;
    for (let trial = 0; trial < 12; trial += 1) {
      const a00 = h00 + lambda;
      const a11 = h11 + lambda;
      const det = a00 * a11 - h01 * h01;
      if (Math.abs(det) < 1e-16) {
        lambda *= 10;
        continue;
      }
      const s0 = -(a11 * g0 - h01 * g1) / det;
      const s1 = -(-h01 * g0 + a00 * g1) / det;
      const clamped = clampToBounds([theta[0] + s0, theta[1] + s1], bounds);
      const cand: [number, number] = [clamped[0]!, clamped[1]!];
      const obj = negLogPost(cand);
      if (Number.isFinite(obj) && obj < currObj) {
        theta = cand;
        currObj = obj;
        lambda = Math.max(1e-8, lambda * 0.4);
        accepted = true;
        break;
      }
      lambda = Math.min(1e8, lambda * 5);
    }
    if (!accepted) break;
  }

  const fimMap = fisherInformation(model, theta, observationPoints, sigma);
  const f00 = fimMap[0]![0]!;
  const f01 = 0.5 * (fimMap[0]![1]! + fimMap[1]![0]!);
  const f11 = fimMap[1]![1]!;
  const pp00 = f00 + p0;
  const pp11 = f11 + p0;
  const det = Math.max(1e-16, pp00 * pp11 - f01 * f01);
  const c00 = pp11 / det;
  const c01 = -f01 / det;
  const c11 = pp00 / det;

  return {
    thetaMap: theta,
    fimAtMap: [
      [f00, f01],
      [f01, f11],
    ],
    posteriorPrecision: [
      [pp00, f01],
      [f01, pp11],
    ],
    posteriorCov: [
      [c00, c01],
      [c01, c11],
    ],
    marginalStd: [Math.sqrt(Math.max(0, c00)), Math.sqrt(Math.max(0, c11))],
  };
}

export function fimDeltaCostThreshold(confidence: number, df: 1 | 2 = 2): number {
  return 0.5 * chi2Quantile(confidence, df);
}

/**
 * Evaluate exact nonlinear cost rise Delta C along the stiff (v1) and sloppy (v2) FIM eigenvectors
 * in dimensionless local sigma-units u = s * sqrt(lambda_k), alongside the universal local parabola 0.5 * u^2.
 */
export function computePrincipalAxisSlices(
  model: ModelDefinition,
  thetaHat: readonly [number, number],
  fimAnalysis: FimAnalysisResult,
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  uMax = 3.0,
  nPoints = 81,
): PrincipalAxisSlicesResult {
  const c0 = cost(model, thetaHat, observationPoints, data, sigma);
  const [l1, l2] = fimAnalysis.eigen.eigenvalues;
  const [v1, v2] = fimAnalysis.eigen.eigenvectors;
  const p0 = model.parameters[0];
  const p1 = model.parameters[1];
  const min0 = p0?.safeMin ?? -100;
  const max0 = p0?.safeMax ?? 100;
  const min1 = p1?.safeMin ?? -100;
  const max1 = p1?.safeMax ?? 100;

  const evalRay = (u: number, lam: number, vec: readonly [number, number]): number => {
    if (lam <= 1e-12) return NaN;
    const s = u / Math.sqrt(lam);
    const th0 = thetaHat[0] + s * vec[0];
    const th1 = thetaHat[1] + s * vec[1];
    if (th0 < min0 || th0 > max0 || th1 < min1 || th1 > max1) return NaN;
    const val = cost(model, [th0, th1], observationPoints, data, sigma) - c0;
    return Number.isFinite(val) ? Math.max(0, val) : NaN;
  };

  const count = Math.max(11, nPoints);
  const uGrid: number[] = [];
  const quadraticDeltaCost: number[] = [];
  const stiffDeltaCost: number[] = [];
  const sloppyDeltaCost: number[] = [];

  for (let i = 0; i < count; i += 1) {
    const u = -uMax + (2 * uMax * i) / (count - 1);
    uGrid.push(u);
    quadraticDeltaCost.push(0.5 * u * u);
    stiffDeltaCost.push(evalRay(u, l1, v1));
    sloppyDeltaCost.push(evalRay(u, l2, v2));
  }

  return { uGrid, quadraticDeltaCost, stiffDeltaCost, sloppyDeltaCost };
}

/**
 * Decompose Delta-Method epistemic predictive std across t into stiff (v1) and sloppy (v2) FIM eigenmodes:
 * Var_epi(t) = (j(t)·v1)^2 / lambda_1 + (j(t)·v2)^2 / lambda_2.
 */
export function computeDeltaEigenDecomposition(
  model: ModelDefinition,
  thetaHat: readonly [number, number],
  fimAnalysis: FimAnalysisResult,
  tEval: Vector,
): DeltaEigenDecompositionResult {
  const J = jacobian(model, thetaHat, tEval);
  const [l1, l2] = fimAnalysis.eigen.eigenvalues;
  const [v1, v2] = fimAnalysis.eigen.eigenvectors;
  const cutoff = Math.max(1e-10, 1e-10 * l1);
  const inv1 = l1 > cutoff ? 1 / l1 : 0;
  const inv2 = l2 > cutoff ? 1 / l2 : 0;

  const stiffStd: number[] = [];
  const sloppyStd: number[] = [];
  const epistemicStd: number[] = [];
  const sloppyVarianceShare: number[] = [];

  for (let i = 0; i < tEval.length; i += 1) {
    const j0 = J[i]![0]!;
    const j1 = J[i]![1]!;
    const proj1 = j0 * v1[0] + j1 * v1[1];
    const proj2 = j0 * v2[0] + j1 * v2[1];
    const var1 = proj1 * proj1 * inv1;
    const var2 = proj2 * proj2 * inv2;
    const totVar = var1 + var2;
    stiffStd.push(Math.sqrt(var1));
    sloppyStd.push(Math.sqrt(var2));
    epistemicStd.push(Math.sqrt(totVar));
    sloppyVarianceShare.push(totVar > 1e-18 ? var2 / totVar : 0);
  }

  return {
    tEval: [...tEval],
    stiffStd,
    sloppyStd,
    epistemicStd,
    sloppyVarianceShare,
  };
}

/**
 * Sweep Gaussian prior width sigma_0 to show how Laplace posterior principal stds
 * 1 / sqrt(lambda_k + sigma_0^-2) smoothly bridge prior-dominated and data-dominated regimes.
 */
export function computeLaplacePriorSweep(
  fimAnalysis: FimAnalysisResult,
  sigma0Min = 0.15,
  sigma0Max = 3.0,
  nPoints = 64,
): LaplacePriorSweepResult {
  const [l1, l2] = fimAnalysis.eigen.eigenvalues;
  const count = Math.max(12, nPoints);
  const sigma0Grid: number[] = [];
  const stiffPosteriorStd: number[] = [];
  const sloppyPosteriorStd: number[] = [];

  for (let i = 0; i < count; i += 1) {
    const s0 = sigma0Min + ((sigma0Max - sigma0Min) * i) / (count - 1);
    const p0 = 1 / (s0 * s0);
    sigma0Grid.push(s0);
    stiffPosteriorStd.push(1 / Math.sqrt(Math.max(l1, 0) + p0));
    sloppyPosteriorStd.push(1 / Math.sqrt(Math.max(l2, 0) + p0));
  }

  return {
    sigma0Grid,
    stiffPosteriorStd,
    sloppyPosteriorStd,
    stiffDataLimit: l1 > 1e-10 ? 1 / Math.sqrt(l1) : Infinity,
    sloppyDataLimit: l2 > 1e-10 ? 1 / Math.sqrt(l2) : Infinity,
  };
}

/**
 * Sample the exact negative log-posterior U(theta) = C(theta) + 0.5 * ||theta - mu0||^2 / sigma0^2
 * on a 2-D grid so the Laplace Gaussian ellipse can be compared directly against exact posterior contours.
 */
export function samplePosteriorCostGrid(
  model: ModelDefinition,
  bounds: readonly [Bounds, Bounds],
  observationPoints: Vector,
  data: Vector,
  sigma: Vector,
  priorMean: readonly [number, number],
  priorStd: number,
  resolution = 64,
): CostGrid {
  const [bx, by] = bounds;
  const safeStd = Math.max(priorStd, 0.05);
  const p0 = 1 / (safeStd * safeStd);
  const values = new Float64Array(resolution * resolution);
  let minCost = Infinity;
  let maxCost = -Infinity;

  for (let row = 0; row < resolution; row += 1) {
    const ty = by[0] + ((by[1] - by[0]) * row) / (resolution - 1);
    const d1 = ty - priorMean[1];
    for (let col = 0; col < resolution; col += 1) {
      const tx = bx[0] + ((bx[1] - bx[0]) * col) / (resolution - 1);
      const d0 = tx - priorMean[0];
      const u = cost(model, [tx, ty], observationPoints, data, sigma) + 0.5 * p0 * (d0 * d0 + d1 * d1);
      values[row * resolution + col] = u;
      if (Number.isFinite(u)) {
        if (u < minCost) minCost = u;
        if (u > maxCost) maxCost = u;
      }
    }
  }
  return { resolution, bounds, values, minCost, maxCost };
}

/**
 * Compute what fraction of the MAP shift (theta_MAP - theta_MLE) points along the sloppy eigenvector v2.
 */
export function computeSloppyShiftShare(
  thetaMle: readonly [number, number],
  thetaMap: readonly [number, number],
  fimAnalysis: FimAnalysisResult,
): { readonly shiftNorm: number; readonly sloppyShare: number } {
  const dx = thetaMap[0] - thetaMle[0];
  const dy = thetaMap[1] - thetaMle[1];
  const norm2 = dx * dx + dy * dy;
  if (norm2 <= 1e-18) return { shiftNorm: 0, sloppyShare: 0 };
  const [, v2] = fimAnalysis.eigen.eigenvectors;
  const proj2 = dx * v2[0] + dy * v2[1];
  return {
    shiftNorm: Math.sqrt(norm2),
    sloppyShare: Math.min(1, Math.max(0, (proj2 * proj2) / norm2)),
  };
}
