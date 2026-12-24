import { normalQuantile } from './core';
import { createRng } from './prng';
import type { Vector } from './types';

export type GpKernelKind = 'rbf' | 'matern32' | 'matern52';

export interface GpModel {
  readonly kernel: GpKernelKind;
  readonly lengthScale: number;
  readonly outputScale: number;
  readonly noiseStd: number;
  readonly xTrain: readonly number[];
  readonly yMean: number;
  readonly cholL: readonly (readonly number[])[];
  readonly alphaVec: readonly number[];
  readonly logMarginalLikelihood: number;
}

export interface GpPredictionResult {
  readonly xEval: readonly number[];
  readonly mean: readonly number[];
  readonly epistemicStd: readonly number[];
  readonly totalStd: readonly number[];
  readonly confLower: readonly number[];
  readonly confUpper: readonly number[];
  readonly predLower: readonly number[];
  readonly predUpper: readonly number[];
}

export function evalKernel1D(
  x1: number,
  x2: number,
  kernel: GpKernelKind,
  lengthScale: number,
  outputScale: number,
): number {
  const r = Math.abs(x1 - x2) / Math.max(lengthScale, 1e-4);
  const s2 = outputScale * outputScale;
  if (kernel === 'rbf') return s2 * Math.exp(-0.5 * r * r);
  if (kernel === 'matern32') {
    const z = Math.sqrt(3) * r;
    return s2 * (1 + z) * Math.exp(-z);
  }
  const z = Math.sqrt(5) * r;
  return s2 * (1 + z + (z * z) / 3) * Math.exp(-z);
}

function choleskyLower(A: readonly (readonly number[])[]): number[][] | null {
  const n = A.length;
  const L: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j <= i; j += 1) {
      let sum = 0;
      for (let k = 0; k < j; k += 1) sum += L[i]![k]! * L[j]![k]!;
      if (i === j) {
        const diag = A[i]![i]! - sum;
        if (diag <= 1e-14) return null;
        L[i]![j] = Math.sqrt(diag);
      } else {
        L[i]![j] = (A[i]![j]! - sum) / L[j]![j]!;
      }
    }
  }
  return L;
}

function solveLower(L: readonly (readonly number[])[], b: Vector): number[] {
  const n = L.length;
  const x = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i += 1) {
    let s = b[i]!;
    for (let j = 0; j < i; j += 1) s -= L[i]![j]! * x[j]!;
    x[i] = s / L[i]![i]!;
  }
  return x;
}

function solveUpperFromLower(L: readonly (readonly number[])[], b: Vector): number[] {
  const n = L.length;
  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) {
    let s = b[i]!;
    for (let j = i + 1; j < n; j += 1) s -= L[j]![i]! * x[j]!;
    x[i] = s / L[i]![i]!;
  }
  return x;
}

export function fitGaussianProcess(
  xTrain: Vector,
  yTrain: Vector,
  kernel: GpKernelKind = 'matern52',
  lengthScale = 0.8,
  outputScale = 0.45,
  noiseStd = 0.05,
): GpModel {
  const n = xTrain.length;
  const yMean = yTrain.reduce((a, v) => a + v, 0) / Math.max(n, 1);
  const yc = yTrain.map((v) => v - yMean);

  const K: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => {
      const val = evalKernel1D(xTrain[i]!, xTrain[j]!, kernel, lengthScale, outputScale);
      return i === j ? val + noiseStd * noiseStd + 1e-7 : val;
    }),
  );

  let L = choleskyLower(K);
  if (!L) {
    for (let i = 0; i < n; i += 1) K[i]![i] = K[i]![i]! + 1e-4;
    L = choleskyLower(K)!;
  }
  const v = solveLower(L, yc);
  const alphaVec = solveUpperFromLower(L, v);

  let logDet = 0;
  let dataFit = 0;
  for (let i = 0; i < n; i += 1) {
    logDet += 2 * Math.log(L[i]![i]!);
    dataFit += yc[i]! * alphaVec[i]!;
  }
  const logMarginalLikelihood = -0.5 * (dataFit + logDet + n * Math.log(2 * Math.PI));

  return {
    kernel,
    lengthScale,
    outputScale,
    noiseStd,
    xTrain: [...xTrain],
    yMean,
    cholL: L,
    alphaVec,
    logMarginalLikelihood,
  };
}

export function predictGaussianProcess(
  gp: GpModel,
  xEval: Vector,
  confidence = 0.95,
): GpPredictionResult {
  const z = normalQuantile(0.5 + 0.5 * confidence);
  const n = gp.xTrain.length;
  const mean: number[] = [];
  const epistemicStd: number[] = [];
  const totalStd: number[] = [];
  const confLower: number[] = [];
  const confUpper: number[] = [];
  const predLower: number[] = [];
  const predUpper: number[] = [];
  const kSelf = gp.outputScale * gp.outputScale;
  const nVar = gp.noiseStd * gp.noiseStd;

  for (let q = 0; q < xEval.length; q += 1) {
    const xq = xEval[q]!;
    const ks = new Array<number>(n);
    let mu = gp.yMean;
    for (let i = 0; i < n; i += 1) {
      const kVal = evalKernel1D(xq, gp.xTrain[i]!, gp.kernel, gp.lengthScale, gp.outputScale);
      ks[i] = kVal;
      mu += kVal * gp.alphaVec[i]!;
    }
    const v = solveLower(gp.cholL, ks);
    let vSq = 0;
    for (let i = 0; i < n; i += 1) vSq += v[i]! * v[i]!;
    const epVar = Math.max(0, kSelf - vSq);
    const epSd = Math.sqrt(epVar);
    const totSd = Math.sqrt(epVar + nVar);
    mean.push(mu);
    epistemicStd.push(epSd);
    totalStd.push(totSd);
    confLower.push(mu - z * epSd);
    confUpper.push(mu + z * epSd);
    predLower.push(mu - z * totSd);
    predUpper.push(mu + z * totSd);
  }

  return {
    xEval: [...xEval],
    mean,
    epistemicStd,
    totalStd,
    confLower,
    confUpper,
    predLower,
    predUpper,
  };
}

export function sampleGpPosterior(
  gp: GpModel,
  xEval: Vector,
  nSamples = 6,
  seed = 17,
): number[][] {
  const m = xEval.length;
  const n = gp.xTrain.length;
  const pred = predictGaussianProcess(gp, xEval);
  const V: number[][] = Array.from({ length: m }, (_, q) => {
    const ks = Array.from({ length: n }, (_, i) =>
      evalKernel1D(xEval[q]!, gp.xTrain[i]!, gp.kernel, gp.lengthScale, gp.outputScale),
    );
    return solveLower(gp.cholL, ks);
  });

  const cov: number[][] = Array.from({ length: m }, (_, i) =>
    Array.from({ length: m }, (_, j) => {
      let dot = 0;
      for (let k = 0; k < n; k += 1) dot += V[i]![k]! * V[j]![k]!;
      const val =
        evalKernel1D(xEval[i]!, xEval[j]!, gp.kernel, gp.lengthScale, gp.outputScale) - dot;
      return i === j ? val + 1e-6 : val;
    }),
  );
  const L = choleskyLower(cov);
  if (!L) return [];
  const rng = createRng(seed);
  return Array.from({ length: nSamples }, () => {
    const zVec = Array.from({ length: m }, () => rng.normal(0, 1));
    return Array.from({ length: m }, (_, i) => {
      let s = pred.mean[i]!;
      for (let j = 0; j <= i; j += 1) s += L[i]![j]! * zVec[j]!;
      return s;
    });
  });
}
